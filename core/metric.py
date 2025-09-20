import numpy as np
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
import torch

__all__ = ['MetricsTop']


class MetricsTop():
    def __init__(self):
        self.metrics_dict = {
            'MOSI': self.__eval_mosi_regression,
            'MOSEI': self.__eval_mosei_regression,
            'SIMS': self.__eval_sims_regression,
            'SIMSV2': self.__eval_sims_regression,
            'EXTERNAL_KNOWLEDGE': self.__eval_external_knowledge_regression
        }

    def __multiclass_acc(self, y_pred, y_true):
        return np.sum(y_pred == y_true) / float(len(y_true))

    def __eval_mosei_regression(self, y_pred, y_true, exclude_zero=False):
        test_preds = y_pred.view(-1).cpu().detach().numpy()
        test_truth = y_true.view(-1).cpu().detach().numpy()

        test_preds_a7 = np.clip(test_preds, a_min=-3., a_max=3.)
        test_truth_a7 = np.clip(test_truth, a_min=-3., a_max=3.)
        test_preds_a5 = np.clip(test_preds, a_min=-2., a_max=2.)
        test_truth_a5 = np.clip(test_truth, a_min=-2., a_max=2.)
        test_preds_a3 = np.clip(test_preds, a_min=-1., a_max=1.)
        test_truth_a3 = np.clip(test_truth, a_min=-1., a_max=1.)

        mae = np.mean(np.absolute(test_preds - test_truth))
        corr = np.corrcoef(test_preds, test_truth)[0][1]
        mult_a7 = self.__multiclass_acc(test_preds_a7, test_truth_a7)
        mult_a5 = self.__multiclass_acc(test_preds_a5, test_truth_a5)
        mult_a3 = self.__multiclass_acc(test_preds_a3, test_truth_a3)

        non_zeros = np.array([i for i, e in enumerate(test_truth) if e != 0])
        non_zeros_binary_truth = (test_truth[non_zeros] > 0)
        non_zeros_binary_preds = (test_preds[non_zeros] > 0)

        non_zeros_acc2 = accuracy_score(non_zeros_binary_preds, non_zeros_binary_truth)
        non_zeros_f1_score = f1_score(non_zeros_binary_preds, non_zeros_binary_truth, average='weighted')

        binary_truth = (test_truth >= 0)
        binary_preds = (test_preds >= 0)
        acc2 = accuracy_score(binary_preds, binary_truth)
        f_score = f1_score(binary_preds, binary_truth, average='weighted')

        eval_results = {
            "Has0_acc_2":   round(acc2, 4),
            "Has0_F1_score": round(f_score, 4),
            "Non0_acc_2":   round(non_zeros_acc2, 4),
            "Non0_F1_score": round(non_zeros_f1_score, 4),
            "Mult_acc_5": round(mult_a5, 4),
            "Mult_acc_7": round(mult_a7, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4)
        }
        return eval_results

    def __eval_mosi_regression(self, y_pred, y_true):
        return self.__eval_mosei_regression(y_pred, y_true)

    def __eval_sims_regression(self, y_pred, y_true):
        test_preds = y_pred.view(-1).cpu().detach().numpy()
        test_truth = y_true.view(-1).cpu().detach().numpy()
        test_preds = np.clip(test_preds, a_min=-1., a_max=1.)
        test_truth = np.clip(test_truth, a_min=-1., a_max=1.)

        ms_2 = [-1.01, 0.0, 1.01]
        test_preds_a2 = test_preds.copy()
        test_truth_a2 = test_truth.copy()
        for i in range(2):
            test_preds_a2[np.logical_and(test_preds > ms_2[i], test_preds <= ms_2[i+1])] = i
        for i in range(2):
            test_truth_a2[np.logical_and(test_truth > ms_2[i], test_truth <= ms_2[i+1])] = i

        ms_3 = [-1.01, -0.1, 0.1, 1.01]
        test_preds_a3 = test_preds.copy()
        test_truth_a3 = test_truth.copy()
        for i in range(3):
            test_preds_a3[np.logical_and(test_preds > ms_3[i], test_preds <= ms_3[i+1])] = i
        for i in range(3):
            test_truth_a3[np.logical_and(test_truth > ms_3[i], test_truth <= ms_3[i+1])] = i

        ms_5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
        test_preds_a5 = test_preds.copy()
        test_truth_a5 = test_truth.copy()
        for i in range(5):
            test_preds_a5[np.logical_and(test_preds > ms_5[i], test_preds <= ms_5[i+1])] = i
        for i in range(5):
            test_truth_a5[np.logical_and(test_truth > ms_5[i], test_truth <= ms_5[i+1])] = i

        mae = np.mean(np.absolute(test_preds - test_truth))
        corr = np.corrcoef(test_preds, test_truth)[0][1] if test_preds.shape[0] > 1 else 0.0

        mult_a2 = self.__multiclass_acc(test_preds_a2, test_truth_a2)
        mult_a3 = self.__multiclass_acc(test_preds_a3, test_truth_a3)
        mult_a5 = self.__multiclass_acc(test_preds_a5, test_truth_a5)

        f_score = f1_score(test_preds_a2, test_truth_a2, average='weighted')

        eval_results = {
            "Mult_acc_2": round(mult_a2, 4),
            "Mult_acc_3": round(mult_a3, 4),
            "Mult_acc_5": round(mult_a5, 4),
            "F1_score": round(f_score, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4)
        }
        return eval_results

    def __eval_external_knowledge_regression(self, y_pred, y_true):
        return self.__eval_sims_regression(y_pred, y_true)

    def __eval_sims_classification(self, y_pred, y_true):
        if y_true.dim() == 2 and y_true.shape[1] == 1:
            y_true = y_true.squeeze(-1)
        y_true_np = y_true.cpu().detach().numpy()
        y_pred_classes = torch.argmax(y_pred, dim=-1).cpu().detach().numpy()
        class_to_continuous_map = np.array([-1.0, 0.0, 1.0])
        test_preds_continuous = class_to_continuous_map[y_pred_classes]
        test_truth_continuous = class_to_continuous_map[y_true_np]
        test_preds_continuous = np.clip(test_preds_continuous, a_min=-1., a_max=1.)
        test_truth_continuous = np.clip(test_truth_continuous, a_min=-1., a_max=1.)

        ms_2 = [-1.01, 0.0, 1.01]
        test_preds_a2 = test_preds_continuous.copy()
        test_truth_a2 = test_truth_continuous.copy()
        for i in range(2):
            test_preds_a2[np.logical_and(test_preds_continuous > ms_2[i], test_preds_continuous <= ms_2[i+1])] = i
        for i in range(2):
            test_truth_a2[np.logical_and(test_truth_continuous > ms_2[i], test_truth_continuous <= ms_2[i+1])] = i

        ms_3 = [-1.01, -0.1, 0.1, 1.01]
        test_preds_a3 = test_preds_continuous.copy()
        test_truth_a3 = test_truth_continuous.copy()
        for i in range(3):
            test_preds_a3[np.logical_and(test_preds_continuous > ms_3[i], test_preds_continuous <= ms_3[i+1])] = i
        for i in range(3):
            test_truth_a3[np.logical_and(test_truth_continuous > ms_3[i], test_truth_continuous <= ms_3[i+1])] = i

        ms_5 = [-1.01, -0.7, -0.1, 0.1, 0.7, 1.01]
        test_preds_a5 = test_preds_continuous.copy()
        test_truth_a5 = test_truth_continuous.copy()
        for i in range(5):
            test_preds_a5[np.logical_and(test_preds_continuous > ms_5[i], test_preds_continuous <= ms_5[i+1])] = i
        for i in range(5):
            test_truth_a5[np.logical_and(test_truth_continuous > ms_5[i], test_truth_continuous <= ms_5[i+1])] = i

        mae = np.mean(np.absolute(test_preds_continuous - test_truth_continuous))
        corr = np.corrcoef(test_preds_continuous, test_truth_continuous)[0][1] if test_preds_continuous.shape[0] > 1 else 0.0

        mult_a2 = self.__multiclass_acc(test_preds_a2, test_truth_a2)
        mult_a3 = self.__multiclass_acc(test_preds_a3, test_truth_a3)
        mult_a5 = self.__multiclass_acc(test_preds_a5, test_truth_a5)

        f_score = f1_score(test_preds_a2, test_truth_a2, average='weighted')

        eval_results = {
            "Mult_acc_2": round(mult_a2, 4),
            "Mult_acc_3": round(mult_a3, 4),
            "Mult_acc_5": round(mult_a5, 4),
            "F1_score": round(f_score, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4)
        }
        return eval_results

    def __eval_external_knowledge_regression(self, y_pred, y_true):
        return self.__eval_sims_regression(y_pred, y_true)

    def getMetics(self, datasetName, train_mode='regression'):
        datasetName = datasetName.upper()
        if datasetName == 'SIMS' or datasetName == 'SIMSV2':
            if train_mode == 'classification':
                print(f"DEBUG: getMetics for {datasetName} in {train_mode} mode, returning __eval_sims_classification.")
                return self.__eval_sims_classification
            else:
                print(f"DEBUG: getMetics for {datasetName} in {train_mode} mode, returning __eval_sims_regression.")
                return self.__eval_sims_regression
        elif datasetName in self.metrics_dict:
            print(f"DEBUG: getMetics for {datasetName} (not SIMS/SIMSV2), returning default regression.")
            return self.metrics_dict[datasetName]
        else:
            raise ValueError(f"Unsupported datasetName: {datasetName}")