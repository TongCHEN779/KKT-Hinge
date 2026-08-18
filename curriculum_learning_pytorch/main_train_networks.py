#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jan 31 18:53:31 2018

@author: guy.hacohen
"""
import numpy as np

import os.path
import sys
import torch
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import datasets.cifar100_subset
import datasets.cifar10
import datasets.cifar100
import models.cifar100_model
import train_pytorch_model
import transfer_learning
import pickle
import argparse
import time
import scipy
import matplotlib.pyplot as plt

def exponent_decay_lr_generator(decay_rate, minimum_lr, batch_to_decay):
    cur_lr = None
    def exponent_decay_lr(initial_lr, batch, history):
        nonlocal cur_lr
        if batch == 0:
            cur_lr = initial_lr
        if (batch % batch_to_decay) == 0 and batch !=0:
            new_lr = cur_lr / decay_rate
            cur_lr = max(new_lr, minimum_lr)
        return cur_lr
    return exponent_decay_lr

def exponent_data_function_generator(dataset, order, batches_to_increase,
                                     increase_amount, starting_percent,
                                     batch_size=100):

    size_data = dataset.x_train.shape[0]
    
    cur_percent = 1
    cur_data_x = dataset.x_train
    cur_data_y = dataset.y_test_labels
    
    
    def data_function(x, y, batch, history, model):
        nonlocal cur_percent, cur_data_x, cur_data_y
        
        if batch % batches_to_increase == 0:
            if batch == 0:
                percent = starting_percent
            else:
                percent = min(cur_percent*increase_amount, 1)
            if percent != cur_percent:
                cur_percent = percent
                data_limit = int(np.ceil(size_data * percent))
                new_data = order[:data_limit]
                cur_data_x = dataset.x_train[new_data, :, :, :]
                cur_data_y = dataset.y_train_labels[new_data, :]               
        return cur_data_x, cur_data_y

    return data_function

def order_by_loss(dataset, model):
    size_train = len(dataset.y_train)
    scores = train_pytorch_model.predict_model(model, dataset.x_train)
    hardness_score = scores[list(range(size_train)), dataset.y_train]
    res = np.asarray(sorted(range(len(hardness_score)), key=lambda k: hardness_score[k], reverse=True))
    return res

def balance_order(order, dataset):
    num_classes = dataset.n_classes
    size_each_class = dataset.x_train.shape[0] // num_classes
    class_orders = []
    for cls in range(num_classes):
        class_orders.append([i for i in range(len(order)) if dataset.y_train[order[i]] == cls])
    new_order = []
    ## take each group containing the next easiest image for each class,
    ## and putting them according to diffuclt-level in the new order
    for group_idx in range(size_each_class):
        group = sorted([class_orders[cls][group_idx] for cls in range(num_classes)])
        for idx in group:
            new_order.append(order[idx])
    return new_order


def data_function_from_input(curriculum, batch_size,
                             dataset, order, batch_increase,
                             increase_amount, starting_percent):
    if curriculum == "random":
        np.random.shuffle(order)
        
    if curriculum == "None" or curriculum == "vanilla":
        data_function = train_pytorch_model.basic_data_function
    elif curriculum in ["curriculum", "vanilla", "anti", "random"]:
        data_function = exponent_data_function_generator(dataset, order, batch_increase, increase_amount,
                                                         starting_percent, batch_size=batch_size)
        
    else:
        print("unsupprted condition (not vanilla/curriculum/random/anti)")
        print("got the value:", curriculum)
        raise ValueError
    return data_function


def load_dataset(dataset_name):
    if dataset_name == "small_mammals":
        dataset = datasets.cifar100_subset.Cifar100_Subset(supeclass_idx=16, normalize=False)
        dataset.name = "small_mammals"  # Force standard naming for downstream tasks
        
    elif dataset_name.startswith('cifar100_subset'):
        superclass_idx = int(dataset_name[len("cifar100_subset_"):])
        dataset = datasets.cifar100_subset.Cifar100_Subset(supeclass_idx=superclass_idx,
                                                  normalize=False)
    
    elif dataset_name == "cifar10":
        dataset = datasets.cifar10.Cifar10(normalize=False)

    elif dataset_name == "cifar100":
        dataset = datasets.cifar100.Cifar100(normalize=False)
        
    else:
        print("do not support datset: %s" % dataset_name)
        raise ValueError

    return dataset


def load_model():
    return models.cifar100_model.Cifar100_Model()


def load_order(order_name, dataset):
    classic_networks = ["vgg16", "vgg19", "inception", "xception", "resnet"]
    
    if order_name in classic_networks:
        network_name = order_name
        dataset.data_dir = os.path.join("./data/", dataset.name + r"/")
        if not os.path.exists(dataset.data_dir):
            os.makedirs(dataset.data_dir)
            
        if not transfer_learning.svm_scores_exists(dataset, network_name=network_name):
            if order_name == "inception":
                (transfer_values_train, transfer_values_test) = transfer_learning.get_transfer_values_inception(dataset)
            else:
                (transfer_values_train, transfer_values_test) = transfer_learning.get_transfer_values_classic_networks(dataset, network_name)
        else:
            (transfer_values_train, transfer_values_test) = (None, None)

        train_scores, test_scores = transfer_learning.get_svm_scores(
            transfer_values_train, dataset.y_train,
            transfer_values_test, dataset.y_test, dataset,
            network_name=network_name
        )
        order = transfer_learning.rank_data_according_to_score(train_scores, dataset.y_train)

    elif order_name in ["dsv_low_to_high", "dsv_high_to_low"]:
        pt_file = "result_cifar10.pt" if dataset.name == "cifar10" else f"result_{dataset.name}.pt"
            
        if not os.path.exists(pt_file):
            raise FileNotFoundError(f"DSV file not found at: {pt_file}")
            
        data_dict = torch.load(pt_file, map_location="cpu")
        c_values = data_dict['c']
        
        if torch.is_tensor(c_values):
            c_values = c_values.numpy().squeeze()
            
        if order_name == "dsv_low_to_high":
            order = np.argsort(c_values)
        else:
            order = np.argsort(c_values)[::-1]

    elif order_name == "dsv_easiness_product":
        # Resolve DSV file cleanly
        pt_file = "result_cifar10_aligned.pt" if dataset.name == "cifar10" else f"result_{dataset.name}.pt"
            
        if not os.path.exists(pt_file):
            raise FileNotFoundError(f"DSV file not found at: {pt_file}")
            
        data_dict = torch.load(pt_file, map_location="cpu")
        c_values = data_dict['c']
        if torch.is_tensor(c_values):
            c_values = c_values.numpy().squeeze()

        # 2. Load Inception SVM scores
        dataset.data_dir = os.path.join("./data/", dataset.name + r"/")
        if not transfer_learning.svm_scores_exists(dataset, network_name="inception"):
            (transfer_values_train, transfer_values_test) = transfer_learning.get_transfer_values_inception(dataset)
        else:
            (transfer_values_train, transfer_values_test) = (None, None)

        train_scores, _ = transfer_learning.get_svm_scores(
            transfer_values_train, dataset.y_train,
            transfer_values_test, dataset.y_test, dataset,
            network_name="inception"
        )
        easiness_scores = np.array(train_scores).squeeze()

        # 3. Extract 1D confidence score for each sample's true class label
        if easiness_scores.ndim == 2:
            y_train = np.array(dataset.y_train if hasattr(dataset, 'y_train') else dataset.targets)
            easiness_scores = easiness_scores[np.arange(len(easiness_scores)), y_train]

        # 4. Element-wise product and descending sort
        composite_score = c_values * easiness_scores
        order = np.argsort(composite_score)[::-1]
        
    else:
        print("do not support order: %s" % order_name)
        raise ValueError
    
    return order


def combine_histories(history_list):
    
    num_repeats = len(history_list)
    
    combined_history = history_list[0].copy()
    for key in ["loss", "acc", "val_loss", "val_acc"]:
        size_key = len(history_list[0][key])
        results = np.zeros((num_repeats, size_key))
        for i in range(num_repeats):
            results[i, :] = history_list[i][key]
        combined_history[key] = np.mean(results, axis=0)
        if key == "acc":
            if num_repeats >1:
                combined_history["std_acc"] = scipy.stats.sem(results, axis=0)
            else:
                combined_history["std_acc"] = None
        if key == "val_acc":
            if num_repeats >1:
                combined_history["std_val_acc"] = scipy.stats.sem(results, axis=0)
            else:
                combined_history["std_val_acc"] = None
    
    return combined_history



def graph_from_history(history, plot_train=False, plot_test=True):
    
    fig, axs = plt.subplots(figsize=(10,5))
    
    if plot_train:
        x = np.array(history['batch_num'])
        y = history['acc'][x]
        error = history['std_acc'][x]
        
        if error is not None:
            axs.errorbar(x, y, error, marker='^', label="train")
        else:
            plt.plot(x, y, label="train")
    
    if plot_test:
        x = np.array(history['batch_num'])
        y = history['val_acc']
        error = history['std_val_acc']
        
        if error is not None:
            axs.errorbar(x, y, error, marker='^', label="test")
        else:
            plt.plot(x, y, label="test")
        
        
    
    axs.set_xlabel("batch number")
    axs.set_ylabel("accuracy")
    plt.legend()
#    axs.legend(loc="best")

def plot_all_results(dataset_name="cifar10", model_name="stVGG", save_dir="."):
    """
    Plots test accuracy comparison curves for history files dynamically
    based on dataset_name.
    """
    prefix = dataset_name # Clean 1:1 mapping

    # Mapping relative to dynamic dataset prefix
    history_files = {
       # f"{prefix}_dsv_easiness_product_history": {"label": "DSV x Easiness", "color": "forestgreen", "linestyle": "-", "marker": "o"},
        f"{prefix}_dsv_low_to_high_history": {"label": "DSV (Easy -> Hard)", "color": "crimson", "linestyle": "-", "marker": "s"},
        f"{prefix}_dsv_high_to_low_history": {"label": "DSV (Hard -> Easy)", "color": "darkorange", "linestyle": "-.", "marker": "^"},
        f"{prefix}_curriculum_history": {"label": "Curriculum (Inception)", "color": "blue", "linestyle": "-", "marker": "d"},
       # f"{prefix}_random_history": {"label": "Random Order", "color": "black", "linestyle": "--", "marker": "x"},
        f"{prefix}_vanilla_history": {"label": "Vanilla (Standard SGDR)", "color": "purple", "linestyle": ":", "marker": "v"},
       # f"{prefix}_anti_history": {"label": "Anti-Curriculum", "color": "gray", "linestyle": "-.", "marker": "*"},
    }

    plt.figure(figsize=(10, 6))
    plt.title(f"Curriculum Learning Comparison - {dataset_name} ({model_name})", fontsize=14)
    plt.xlabel("Evaluation Step / Pacing Phase", fontsize=12)
    plt.ylabel("Test Accuracy (%)", fontsize=12)

    loaded_any = False

    for file_name, style in history_files.items():
        file_path = os.path.join(save_dir, file_name)

        if not os.path.exists(file_path):
            continue

        try:
            with open(file_path, "rb") as f:
                history = pickle.load(f)

            # Handle dict, list of floats, or list of repeat dicts
            acc_values = []
            if isinstance(history, dict):
                acc_values = history.get("test_acc", history.get("val_acc", history.get("acc", [])))
            elif isinstance(history, list) and len(history) > 0:
                if isinstance(history[0], dict):
                    # List of dicts per run/repeat
                    all_accs = [
                        item.get("test_acc", item.get("val_acc", item.get("acc", [])))
                        for item in history if isinstance(item, dict)
                    ]
                    if all_accs:
                        acc_values = np.mean(all_accs, axis=0)
                else:
                    # Direct list of float scores
                    acc_values = history

            if len(acc_values) > 0:
                plt.plot(acc_values, label=style["label"], color=style["color"], linestyle=style["linestyle"], linewidth=2)
                loaded_any = True
                print(f"Successfully loaded: {file_name}")

        except Exception as e:
            print(f"Could not read {file_name}: {e}")

    if not loaded_any:
        print(f"[Error] Could not find or read any history files for prefix '{prefix}' in {save_dir}.")
        plt.close()
        return

    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    
    output_plot = f"comparison_{prefix}.png"
    plt.savefig(output_plot, dpi=300)
    print(f"\n--> Success! Plot saved to: {os.path.abspath(output_plot)}")
    plt.show()

def run_expriment(args):
    dataset = load_dataset(args.dataset)
    model_lib = load_model()

    size_train = dataset.x_train.shape[0]
    num_batches = (args.num_epochs * size_train) // args.batch_size

    lr_scheduler = exponent_decay_lr_generator(args.lr_decay_rate,
                                               args.minimal_lr,
                                               args.lr_batch_size)
    order = load_order(args.order, dataset)

    order = balance_order(order, dataset)    
    
    if args.curriculum == "anti":
        order = np.flip(order, 0)
    elif args.curriculum == "random":
        np.random.shuffle(order)
        
    elif (args.curriculum not in ["None", "curriculum", "vanilla"]):
        print("--curriculum value of %s is not supported!" % args.curriculum)
        raise ValueError
        
    dataset.normalize_dataset()
    if args.output_path:
        output_path = args.output_path
    else:
        output_path = None
    
    ## start expriment
    start_time_all = time.time()
    histories =[]
    for repeat in range(args.repeats):
        
        data_function = data_function_from_input(args.curriculum,
                                                 args.batch_size,
                                                 dataset,
                                                 order,
                                                 args.batch_increase,
                                                 args.increase_amount,
                                                 args.starting_percent)
        
        print("starting repeat number: " + str(repeat + 1))
        model = model_lib.build_classifier_model(dataset)
        
        train_pytorch_model.compile_model(model,
                                          initial_lr=args.learning_rate,
                                          loss='categorical_crossentropy',
                                          optimizer=getattr(args, "optimizer", "sgd"))



        history = train_pytorch_model.train_model_batches(model,
                                                        dataset,
                                                        num_batches,
                                                        verbose=args.verbose,
                                                        batch_size=args.batch_size,
                                                        initial_lr=args.learning_rate,
                                                        lr_scheduler=lr_scheduler,
                                                        data_function=data_function)

        histories.append(history)
        
        
    print("time all: --- %s seconds ---" % (time.time() - start_time_all))
    
    
    combined_history = combine_histories(histories)
    
    if output_path:
        with open(output_path + "_history", 'wb') as file_pi:
            pickle.dump(combined_history, file_pi)
        
    print("training acc:", combined_history['acc'][-1])
    print("test acc:", combined_history['val_acc'][-1])
    
    graph_from_history(combined_history, plot_train=False, plot_test=True)
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='')

    parser.add_argument("--dataset", default="small_mammals", help="dataset to use")
    parser.add_argument("--output_path", default=r'', help="where to save the model")
    parser.add_argument("--verbose", default=True, type=bool, help="print more stuff")
    
    parser.add_argument("--curriculum", "-cl", default="curriculum", help="which test case to use. supports: vanilla, curriculum, anti and random")
    parser.add_argument("--batch_size", default=100, type=int, help="determine batch size")
    parser.add_argument("--num_epochs", default=140, type=int, help="number of epochs to train on")
#    parser.add_argument("--num_epochs", default=10, type=int)

#     lr params    
    parser.add_argument("--learning_rate", "-lr", default=0.035, type=float)
    parser.add_argument("--lr_decay_rate", default=1.5, type=float)
    parser.add_argument("--minimal_lr", default=1e-4, type=float)
    parser.add_argument("--lr_batch_size", default=300, type=int)    
    
#    parser.add_argument("--learning_rate", "-lr", default=0.05, type=float, help="initial learning")
#    parser.add_argument("--lr_decay_rate", default=1.8, type=float, help="factor by which we drop learning rate exponentially")
#    parser.add_argument("--minimal_lr", default=1e-4, type=float, help="min learning rate we allow")
#    parser.add_argument("--lr_batch_size", default=500, type=int, help="interval of batches in which we drop the learning rate")    
    
    # curriculum params
    parser.add_argument("--batch_increase", default=100, type=int, help="interval of batches to increase the amount of data we sample from")
    parser.add_argument("--increase_amount", default=1.9, type=float, help="factor by which we increase the amount of data we sample from")
    parser.add_argument("--starting_percent", default=100/2500, type=float, help="percent of data to sample from in the inital batch")
    parser.add_argument("--order", default="inception", help="determine the order of the examples, supports transfer learning. options: inception, vgg16, vgg19, xception, resnet")
    
    parser.add_argument("--repeats", default=1, type=int, help="number of times to repeat the experiment")
    
    args = parser.parse_args()
    
    run_expriment(args)