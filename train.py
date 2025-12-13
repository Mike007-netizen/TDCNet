import numpy as np
import mne
import tasks
from glob import glob
from sklearn.model_selection import GroupKFold
from .tdcnet import TDCNet


def read_data_path(path):
    all_files_path = glob(path)
    patient_file_path = [
        i for i in all_files_path if "PD" in i.split("\\")[-1]
    ]
    healthy_file_path = [
        i for i in all_files_path if "ol" in i.split("\\")[-1]
    ]
    return patient_file_path, healthy_file_path


def read_data(file_path):
    data = mne.read_epochs(file_path, preload=True)
    return data.get_data()


def load_pd_hc_data(data_glob):
    patient_file_path, healthy_file_path = read_data_path(data_glob)

    patients_epochs_array = [
        read_data(subject) for subject in patient_file_path
    ]
    control_epochs_array = [
        read_data(subject) for subject in healthy_file_path
    ]

    patients_epochs_labels = [
        [0] * len(i) for i in patients_epochs_array
    ]
    control_epochs_labels = [
        [1] * len(i) for i in control_epochs_array
    ]

    data_list = patients_epochs_array + control_epochs_array
    label_list = patients_epochs_labels + control_epochs_labels

    groups_list = [
        [i] * len(j) for i, j in enumerate(data_list)
    ]

    data_array = np.vstack(data_list)
    data_array = np.moveaxis(data_array, 1, 2)
    label_array = np.hstack(label_list)
    group_array = np.hstack(groups_list)

    return data_array, label_array, group_array


def compute_metrics_from_confusion(confusion_matrix):
    acc = np.trace(confusion_matrix) / np.sum(confusion_matrix)

    tp = np.diag(confusion_matrix)
    fp = confusion_matrix.sum(axis=0) - tp
    fn = confusion_matrix.sum(axis=1) - tp

    precision_per_class = tp / (tp + fp + 1e-8)
    recall_per_class = tp / (tp + fn + 1e-8)

    precision = precision_per_class.mean()
    recall = recall_per_class.mean()
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return acc, precision, recall, f1


if __name__ == "__main__":

    # 1. 加载数据
    data_array, label_array, group_array = load_pd_hc_data(
        "data/lowa_auto_process_data/*.fif"
    )

    # 2. 定义 GroupKFold
    gkf = GroupKFold(n_splits=5)

    # 3. 交叉验证
    for fold, (train_index, val_index) in enumerate(
        gkf.split(data_array, label_array, groups=group_array), start=1
    ):
        train_data = data_array[train_index]
        train_label = label_array[train_index]

        test_data = data_array[val_index]
        test_label = label_array[val_index]

        # 4. 训练模型
        model = TDCNet()
        model.fit(train_data, n_epochs=50)

        # 5. SVM 评估
        confusion_matrix, _ = tasks.eval_classification(
            model,
            train_data,
            train_label,
            test_data,
            test_label,
            eval_protocol="svm",
        )

        # 6. 计算指标
        acc, precision, recall, f1 = compute_metrics_from_confusion(
            confusion_matrix
        )

        # 7. 输出结果
        print(f"[Fold {fold}]")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}")
        print("-" * 40)
