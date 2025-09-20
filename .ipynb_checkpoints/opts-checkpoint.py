import argparse

def parse_opts():
    parser = argparse.ArgumentParser()
    arguments = {
        'dataset': [
            dict(name='--datasetName',
                 type=str,
                 default='mosi',
                 help='mosi, mosei, sims or simsv2'),
            dict(name='--dataPath',
                 default="/root/autodl-tmp/KuDA-main/data/MSA Datasets/MOSI/Processed/unaligned_50.pkl",
                 type=str,
                 help=' '),
            dict(name='--seq_lens',
                 default=[50, 50, 50],
                 type=list,
                 help='the length of T, V, A modalities; sims: [39, 55, 400]; simsv2: []; mosi: [50, 50, 50]; mosei: []'),
            dict(name='--num_workers',
                 default=8,
                 type=int,
                 help=' '),
            dict(name='--train_mode',
                 default="regression",
                 type=str,
                 help=' '),
            dict(name='--full_data',
                 action='store_true',
                 help='use complete data without modality dropping'),
            dict(name='--drop_rate',
                 type=float,
                 default=0.6,
                 help='modality dropping probability'),
        ],


        'network': [
            dict(name='--fusion_layers', default=3, type=int),
            dict(name='--dropout', default=0.3, type=float),
            dict(name='--hidden_size', default=256, type=int),
            dict(name='--ffn_size', default=512, type=int),
            # Transformer related parameters
            dict(name='--attn_dropout', default=0.1, type=float, help='attention dropout'),
            dict(name='--attn_dropout_a', default=0.1, type=float, help='audio attention dropout'),
            dict(name='--attn_dropout_v', default=0.1, type=float, help='visual attention dropout'),
            dict(name='--relu_dropout', default=0.1, type=float, help='ReLU dropout'),
            dict(name='--embed_dropout', default=0.25, type=float, help='embedding dropout'),
            dict(name='--res_dropout', default=0.1, type=float, help='residual dropout'),
            dict(name='--out_dropout', default=0.1, type=float, help='output dropout'),
            dict(name='--nlevels', default=5, type=int, help='number of Transformer layers'),
            dict(name='--proj_dim', default=256, type=int, help='projection dimension'),
            dict(name='--num_heads', default=4, type=int, help='number of attention heads'),
            dict(name='--attn_mask', action='store_false', help='use attention mask'),
            dict(name='--prompt_dim', default=256, type=int),
            dict(name='--prompt_length', default=16, type=int),
            dict(name='--max_depth',type=int, default=5,
                 help='maximum depth values (can be list for different modules)'),
            dict(name='--output_droupout_prob', type=float, default=0.0)


        ],

        'common': [
            dict(name='--seed', default=1111, type=int),
            dict(name='--batch_size', default=32, type=int),
            dict(name='--lr', type=float, default=3e-5),
            dict(name='--weight_decay', type=float, default=1e-5),
            dict(name='--n_epochs', default=50, type=int, help='Number of total epochs to run'),
            dict(name='--log_path', default='./log/', type=str, help='Logger path for saving logs'),
            # Optimization related parameters
            dict(name='--clip', default=0.8, type=float, help='gradient clipping'),
            dict(name='--optim', default='Adam', type=str, help='optimizer type'),
            dict(name='--when', default=10, type=int, help='when to decay LR'),
            dict(name='--no_cuda', action='store_true', help='disable CUDA'),
            dict(name='--name', default=None, type=str, help='experiment name')
        ]
    }


    for group in arguments.values():
        for argument in group:
            name = argument['name']
            del argument['name']
            parser.add_argument(name, **argument)

    args = parser.parse_args()
    return args
