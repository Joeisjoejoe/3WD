import argparse
import torch
import torch.nn.functional as F
from tqdm import tqdm
from core.dataset import MMDataLoader
from core.scheduler import get_scheduler
from core.utils import AverageMeter, setup_seed, save_model, save_print_results
from models.Encoder_KIAdapter import UniPretrain
from core.metric import MetricsTop
import os
import torch.nn as nn
import os

os.environ["http_proxy"] = "http://127.0.0.1:7897"
os.environ["https_proxy"] = "http://127.0.0.1:7897"

def parse_opts():
    parser = argparse.ArgumentParser(description='Pretrained Adapter')
    parser.add_argument('--datasetName', type=str, default='mosi',
                        help='select external knowledge base for pre-training')
    parser.add_argument('--train_mode', type=str, default='regression',
                        help='type of pre-training labels (regression/classification)')
    parser.add_argument('--dataPath', type=str, default=r'/root/autodl-tmp/KuDA-main/data/MSA Datasets/MOSI/Processed/unaligned_50.pkl',
                        help='path to preprocessed dataset')
    parser.add_argument('--savePath', type=str, default='./pretrainedModel/KnowledgeInjectPretraining/MOSI',
                        help='path to save pre-trained models', choices=
                        ['./pretrainedModel/KnowledgeInjectPretraining/SIMS',
                         './pretrainedModel/KnowledgeInjectPretraining/MOSI',
                         './pretrainedModel/KnowledgeInjectPretraining/MOSEI',
                         './pretrainedModel/KnowledgeInjectPretraining/SIMSv2'])
    parser.add_argument('--seed', type=int, default=1111,
                        help='random seed for reproducibility')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='')
    parser.add_argument('--n_epochs', type=list, default=[50, 50, 50],
                        help='epoch number for training')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='')
    parser.add_argument('--seq_lens', type=list, default=[50, 500, 375],
                        help='features length of each modality for pre-training')
    parser.add_argument('--fea_dims', type=list, default=[768,20,5],
                        help='features length of each modality for pre-training')
    parser.add_argument('--lr', type=int, default=3e-5,
                        help='learning rate')
    parser.add_argument('--weight_decay', type=int, default=1e-3,
                        help='learning rate')
    parser.add_argument('--bert_pretrained', type=str, default=r"/root/autodl-tmp/KuDA-main/pretrainedModel/bert-base-uncased/",
                        help='BERT预训练模型路径或名称')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Transformer隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout比例')
    parser.add_argument('--knowledge_align_loss_weight', type=float, default=0.1,
                        help='知识对齐损失的权重')
    parser.add_argument('--alpha_pre', type=float, default=0.7,
                        help='知识对齐接受阈值')
    parser.add_argument('--beta_pre', type=float, default=0.3,
                        help='知识对齐拒绝阈值')
    parser.add_argument('--pos_align_weight', type=float, default=1.0,
                        help='知识对齐正域损失权重')
    parser.add_argument('--bnd_align_weight', type=float, default=2.0,
                        help='知识对齐边界域损失权重')
    parser.add_argument('--neg_align_weight', type=float, default=5.0,
                        help='知识对齐负域损失权重')
    args = parser.parse_args()
    return args

class KnowledgeAlignmentLoss(nn.Module):
    def __init__(self, alpha_pre, beta_pre, pos_weight, bnd_weight, neg_weight):
        super().__init__()
        self.mse_loss = nn.MSELoss(reduction='none')
        self.alpha_pre = alpha_pre
        self.beta_pre = beta_pre
        self.pos_weight = pos_weight
        self.bnd_weight = bnd_weight
        self.neg_weight = neg_weight

    def forward(self, knowledge_conf_scores):
        target_ones = torch.ones_like(knowledge_conf_scores)
        loss = self.mse_loss(knowledge_conf_scores, target_ones)
        pos_mask = knowledge_conf_scores >= self.alpha_pre
        neg_mask = knowledge_conf_scores <= self.beta_pre
        bnd_mask = ~(pos_mask | neg_mask)
        weighted_loss = torch.zeros_like(loss)
        weighted_loss[pos_mask] = loss[pos_mask] * self.pos_weight
        weighted_loss[bnd_mask] = loss[bnd_mask] * self.bnd_weight
        weighted_loss[neg_mask] = loss[neg_mask] * self.neg_weight
        return weighted_loss.mean()

def train(modality, model, device, dataLoader, optimizer, loss_fn_unimodal_pred, knowledge_align_loss_fn, epoch, metrics, opt):
    model.train()
    losses = AverageMeter()
    y_pred, y_true = [], []
    train_pbar = tqdm(dataLoader, desc='train')
    for batch_idx, data in enumerate(train_pbar):
        optimizer.zero_grad()
        current_inputs = None
        current_padding_mask = None
        if modality == 'T':
            current_inputs = data['text'].to(device)
            if 'padding_mask' in data:
                current_padding_mask = data['padding_mask'].to(device)
        elif modality == 'V':
            current_inputs = data['vision'].to(device)
            if 'vision_padding_mask' in data and data['vision_padding_mask'] is not None:
                current_padding_mask = data['vision_padding_mask'][:, 1:].to(device)
        elif modality == 'A':
            current_inputs = data['audio'].to(device)
            if 'audio_padding_mask' in data and data['audio_padding_mask'] is not None:
                current_padding_mask = data['audio_padding_mask'][:, 1:].to(device)
        else:
            raise ValueError(f"Unknown modality: {modality}")
        uni_hidden, uni_pred, knowledge_conf_score = model(current_inputs, current_padding_mask)
        loss_unimodal = loss_fn_unimodal_pred(uni_pred, data['labels']['M'].to(device).view(-1, 1))
        loss_knowledge_alignment = knowledge_align_loss_fn(knowledge_conf_score)
        total_loss = loss_unimodal + opt.knowledge_align_loss_weight * loss_knowledge_alignment
        total_loss.backward()
        optimizer.step()
        if hasattr(optimizer, 'scheduler_warmup'):
            optimizer.scheduler_warmup.step()
        losses.update(total_loss.item(), current_inputs.shape[0])
        y_pred.append(uni_pred.cpu())
        y_true.append(data['labels']['M'].cpu())
        train_pbar.set_description('train')
        train_pbar.set_postfix({
            'epoch': '{}'.format(epoch),
            'loss': '{:.5f}'.format(losses.value_avg),
            'lr': '{:.2e}'.format(optimizer.param_groups[0]['lr'])
        })
    pred, true = torch.cat(y_pred), torch.cat(y_true)
    train_results = metrics(pred, true)
    return losses.value_avg, train_results

def evaluate(modality, model, device, dataLoader, optimizer, loss_fn_unimodal_pred, knowledge_align_loss_fn, epoch, metrics, opt):
    model.eval()
    losses = AverageMeter()
    y_pred, y_true = [], []
    eval_pbar = tqdm(dataLoader, desc='evaluate')
    with torch.no_grad():
        for batch_idx, data in enumerate(eval_pbar):
            current_inputs = None
            current_padding_mask = None
            if modality == 'T':
                current_inputs = data['text'].to(device)
                if 'padding_mask' in data:
                    current_padding_mask = data['padding_mask'].to(device)
            elif modality == 'V':
                current_inputs = data['vision'].to(device)
                if 'vision_padding_mask' in data and data['vision_padding_mask'] is not None:
                    current_padding_mask = data['vision_padding_mask'][:, 1:].to(device)
            elif modality == 'A':
                current_inputs = data['audio'].to(device)
                if 'audio_padding_mask' in data and data['audio_padding_mask'] is not None:
                    current_padding_mask = data['audio_padding_mask'][:, 1:].to(device)
            else:
                raise ValueError(f"Unknown modality: {modality}")
            uni_hidden, uni_pred, knowledge_conf_score = model(current_inputs, current_padding_mask)
            loss_unimodal = loss_fn_unimodal_pred(uni_pred, data['labels']['M'].to(device).view(-1, 1))
            loss_knowledge_alignment = knowledge_align_loss_fn(knowledge_conf_score)
            total_loss = loss_unimodal + opt.knowledge_align_loss_weight * loss_knowledge_alignment
            losses.update(total_loss.item(), current_inputs.shape[0])
            y_pred.append(uni_pred.cpu())
            y_true.append(data['labels']['M'].cpu())
            eval_pbar.set_description('evaluate')
            eval_pbar.set_postfix({
                'epoch': '{}'.format(epoch),
                'loss': '{:.5f}'.format(losses.value_avg)
            })
    pred, true = torch.cat(y_pred), torch.cat(y_true)
    results = metrics(pred, true)
    return losses.value_avg, results

def test(modality, model, device, dataLoader, optimizer, loss_fn_unimodal_pred, knowledge_align_loss_fn, epoch, metrics, opt):
    model.eval()
    losses = AverageMeter()
    y_pred, y_true = [], []
    test_pbar = tqdm(dataLoader, desc='test')
    with torch.no_grad():
        for batch_idx, data in enumerate(test_pbar):
            current_inputs = None
            current_padding_mask = None
            if modality == 'T':
                current_inputs = data['text'].to(device)
                if 'padding_mask' in data:
                    current_padding_mask = data['padding_mask'].to(device)
            elif modality == 'V':
                current_inputs = data['vision'].to(device)
                if 'vision_padding_mask' in data and data['vision_padding_mask'] is not None:
                    current_padding_mask = data['vision_padding_mask'][:, 1:].to(device)
            elif modality == 'A':
                current_inputs = data['audio'].to(device)
                if 'audio_padding_mask' in data and data['audio_padding_mask'] is not None:
                    current_padding_mask = data['audio_padding_mask'][:, 1:].to(device)
            else:
                raise ValueError(f"Unknown modality: {modality}")
            uni_hidden, uni_pred, knowledge_conf_score = model(current_inputs, current_padding_mask)
            loss_unimodal = loss_fn_unimodal_pred(uni_pred, data['labels']['M'].to(device).view(-1, 1))
            loss_knowledge_alignment = knowledge_align_loss_fn(knowledge_conf_score)
            total_loss = loss_unimodal + opt.knowledge_align_loss_weight * loss_knowledge_alignment
            losses.update(total_loss.item(), current_inputs.shape[0])
            y_pred.append(uni_pred.cpu())
            y_true.append(data['labels']['M'].cpu())
            test_pbar.set_description('test')
            test_pbar.set_postfix({
                'epoch': '{}'.format(epoch),
                'loss': '{:.5f}'.format(losses.value_avg)
            })
    pred, true = torch.cat(y_pred), torch.cat(y_true)
    results = metrics(pred, true)
    return losses.value_avg, results

def main_pretrain():
    opt = parse_opts()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_seed(opt.seed)
    dataLoader = MMDataLoader(opt)
    metrics = MetricsTop().getMetics(opt.datasetName)
    modalities = ['T','V', 'A']
    modal_to_idx = {'T': 0, 'V': 1, 'A': 2}
    for modality in modalities:
        print(f"\n--- Starting pretraining for modality: {modality} ---")
        idx = modal_to_idx[modality]
        current_proj_fea_dim = opt.fea_dims[idx] if modality == 'T' else opt.hidden_dim
        model = UniPretrain(
            modality=modality,
            pretrained=opt.bert_pretrained if modality == 'T' else None,
            num_patches=opt.seq_lens[idx],
            fea_size=opt.fea_dims[idx],
            proj_fea_dim=current_proj_fea_dim,
            drop_out=opt.dropout
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=opt.lr,
            weight_decay=opt.weight_decay
        )
        loss_fn_unimodal_pred = torch.nn.MSELoss()
        knowledge_align_loss_fn = KnowledgeAlignmentLoss(
            alpha_pre=opt.alpha_pre,
            beta_pre=opt.beta_pre,
            pos_weight=opt.pos_align_weight,
            bnd_weight=opt.bnd_align_weight,
            neg_weight=opt.neg_align_weight
        )
        scheduler_warmup = get_scheduler(optimizer, opt.n_epochs[idx])
        optimizer.scheduler_warmup = scheduler_warmup
        best_valid_loss = float('inf')
        for epoch in range(1, opt.n_epochs[idx]+1):
            train_loss, train_results = train(modality, model, device, dataLoader['train'], optimizer, loss_fn_unimodal_pred, knowledge_align_loss_fn, epoch, metrics, opt)
            valid_loss, valid_results = evaluate(modality, model, device, dataLoader['valid'], optimizer, loss_fn_unimodal_pred, knowledge_align_loss_fn, epoch, metrics, opt)
            test_loss, test_results = test(modality, model, device, dataLoader['test'], optimizer, loss_fn_unimodal_pred, knowledge_align_loss_fn, epoch, metrics, opt)
            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                save_path = os.path.join(opt.savePath, f'pretrained_{modality}_best.pt')
                save_model(save_path, valid_results, modality, model)
                print(f"Epoch {epoch}: New best validation loss ({best_valid_loss:.4f}) for {modality} modality. Model saved to {save_path}")
            save_print_results(opt, None, train_results, valid_results, test_results)
    print("\n--- All modalities pretraining finished ---")

if __name__ == '__main__':
    main_pretrain()