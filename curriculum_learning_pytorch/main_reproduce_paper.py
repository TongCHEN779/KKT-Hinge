#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 30 16:53:30 2019

@author: guy.hacohen
"""

from argparse import Namespace
from main_train_networks import plot_all_results, run_expriment


def curriculum_small_mammals(repeats, output_path=""):
    
    args = Namespace(dataset="small_mammals",
                     model='stVGG',
                     output_path=output_path,
                     verbose=False,
                     optimizer="sgd",
                     curriculum="curriculum",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.03,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-4,
                     lr_batch_size=100,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    
    run_expriment(args)

    
def vanilla_small_mammals(repeats, output_path=""):
    
    args = Namespace(dataset="small_mammals",
                     model='stVGG',
                     output_path=output_path,
                     verbose=False,
                     optimizer="sgd",
                     curriculum="vanilla",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.035,
                     lr_decay_rate=1.8,
                     minimal_lr=1e-4,
                     lr_batch_size=600,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    
    run_expriment(args)


def anti_curriculum_small_mammals(repeats, output_path=""):
    
    args = Namespace(dataset="small_mammals",
                     model='stVGG',
                     output_path=output_path,
                     verbose=False,
                     optimizer="sgd",
                     curriculum="anti",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.025,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-4,
                     lr_batch_size=200,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    
    run_expriment(args)


def random_small_mammals(repeats, output_path=""):
    
    args = Namespace(dataset="small_mammals",
                     model='stVGG',
                     output_path=output_path,
                     verbose=False,
                     optimizer="sgd",
                     curriculum="random",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.025,
                     lr_decay_rate=1.3,
                     minimal_lr=1e-4,
                     lr_batch_size=400,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    
    run_expriment(args)


def vanilla_cifar10_st_vgg(repeats, output_path=""):
    args = Namespace(dataset="cifar10",
                     model='stVGG',
                     output_path=output_path,
                     verbose=True,
                     optimizer="sgd",
                     curriculum="vanilla",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.12,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-3,
                     lr_batch_size=700,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    run_expriment(args)

def curriculum_cifar10_st_vgg(repeats, output_path=""):
    args = Namespace(dataset="cifar10",
                     model='stVGG',
                     output_path=output_path,
                     verbose=True,
                     optimizer="sgd",
                     curriculum="curriculum",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.12,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-3,
                     lr_batch_size=700,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    
    run_expriment(args)

def vanilla_cifar100_st_vgg(repeats, output_path=""):
    
    args = Namespace(dataset="cifar100",
                     model='stVGG',
                     output_path=output_path,
                     verbose=True,
                     optimizer="sgd",
                     curriculum="vanilla",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.12,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-3,
                     lr_batch_size=400,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    
    run_expriment(args)

def curriculum_cifar100_st_vgg(repeats, output_path=""):
    args = Namespace(dataset="cifar100",
                     model='stVGG',
                     output_path=output_path,
                     verbose=True,
                     optimizer="sgd",
                     curriculum="curriculum",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.12,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-3,
                     lr_batch_size=400,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    
    run_expriment(args)

def dsv_low_to_high_small_mammals(repeats, output_path=""):
    args = Namespace(dataset="small_mammals",
                     model='stVGG',
                     output_path=output_path,
                     verbose=False,
                     optimizer="sgd",
                     curriculum="curriculum",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.03,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-4,
                     lr_batch_size=100,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="dsv_low_to_high",       # Ascending c_i ordering
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    run_expriment(args)


def dsv_high_to_low_small_mammals(repeats, output_path=""):
    args = Namespace(dataset="small_mammals",
                     model='stVGG',
                     output_path=output_path,
                     verbose=False,
                     optimizer="sgd",
                     curriculum="curriculum",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.03,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-4,
                     lr_batch_size=100,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="dsv_high_to_low",      # Descending c_i ordering
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    run_expriment(args)
def dsv_low_to_high_cifar10(repeats, output_path=""):
    args = Namespace(dataset="cifar10",
                     model='stVGG',
                     output_path=output_path,
                     verbose=False,
                     optimizer="sgd",
                     curriculum="curriculum",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.12,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-3,
                     lr_batch_size=700,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="dsv_low_to_high",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    run_expriment(args)


def dsv_high_to_low_cifar10(repeats, output_path=""):
    args = Namespace(dataset="cifar10",
                     model='stVGG',
                     output_path=output_path,
                     verbose=False,
                     optimizer="sgd",
                     curriculum="curriculum",
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.12,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-3,
                     lr_batch_size=700,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="dsv_high_to_low",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    run_expriment(args)

def anti_curriculum_cifar10_st_vgg(repeats, output_path=""):
    args = Namespace(dataset="cifar10",
                     model='stVGG',
                     output_path=output_path,
                     verbose=True,
                     optimizer="sgd",
                     curriculum="anti",             # Hard-to-Easy ordering using Inception scores
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.12,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-3,
                     lr_batch_size=700,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    run_expriment(args)

def random_cifar10_st_vgg(repeats, output_path=""):
    args = Namespace(dataset="cifar10",
                     model='stVGG',
                     output_path=output_path,
                     verbose=True,
                     optimizer="sgd",
                     curriculum="random",           # Randomly shuffled sample availability
                     batch_size=100,
                     num_epochs=140,
                     learning_rate=0.12,
                     lr_decay_rate=1.1,
                     minimal_lr=1e-3,
                     lr_batch_size=700,
                     batch_increase=100,
                     increase_amount=1.9,
                     starting_percent=0.04,
                     order="inception",
                     test_each=50,
                     repeats=repeats,
                     balance=True)
    run_expriment(args)

def dsv_easiness_product_small_mammals(repeats, output_path=""):
    """
    Runs the DSV * Easiness product curriculum experiment on Small Mammals (cifar100_subset_16).
    """
    args = Namespace(
        dataset="small_mammals",
        model='stVGG',
        output_path=output_path,
        verbose=True,
        optimizer="sgd",
        curriculum="curriculum",
        batch_size=100,
        num_epochs=140,
        learning_rate=0.03,
        lr_decay_rate=1.1,
        minimal_lr=1e-4,
        lr_batch_size=100,
        batch_increase=100,
        increase_amount=1.9,
        starting_percent=0.04,
        order="dsv_easiness_product",
        test_each=50,
        repeats=repeats,
        balance=True
    )
    run_expriment(args)


def dsv_easiness_product_cifar10(repeats, output_path=""):
    """
    Runs the DSV * Easiness product curriculum experiment on CIFAR-10.
    """
    args = Namespace(
        dataset="cifar10",
        model='stVGG',
        output_path=output_path,
        verbose=False,
        optimizer="sgd",
        curriculum="curriculum",
        batch_size=100,
        num_epochs=140,
        learning_rate=0.12,
        lr_decay_rate=1.1,
        minimal_lr=1e-3,
        lr_batch_size=700,
        batch_increase=100,
        increase_amount=1.9,
        starting_percent=0.04,
        order="dsv_easiness_product",
        test_each=50,
        repeats=repeats,
        balance=True
    )
    run_expriment(args)
    
if __name__ == "__main__":
    num_repeats = 3

    # print("--- 1/4 Running DSV Low-to-High (Easy -> Hard) ---")
    # dsv_low_to_high_small_mammals(
    #     num_repeats, output_path="small_mammals_dsv_low_to_high"
    # )

    # print("\n--- 2/4 Running DSV High-to-Low (Hard -> Easy) ---")
    # dsv_high_to_low_small_mammals(
    #     num_repeats, output_path="small_mammals_dsv_high_to_low"
    # )

    # print("\n--- 3/4 Running Standard Inception Curriculum ---")
    # curriculum_small_mammals(
    #     num_repeats, output_path="small_mammals_curriculum"
    # )

    # print("\n--- 4/4 Running Vanilla Baseline ---")
    # vanilla_small_mammals(num_repeats, output_path="small_mammals_vanilla")

    # print("\n--- Generating Comparison Plot ---")
    # plot_all_results("small_mammals", "stVGG")
    print("--- 1/4 Running CIFAR-10 DSV Low-to-High (Easy -> Hard) ---")
    dsv_low_to_high_cifar10(
        num_repeats, output_path="cifar10_dsv_low_to_high"
    )

    print("\n--- 2/4 Running CIFAR-10 DSV High-to-Low (Hard -> Easy) ---")
    dsv_high_to_low_cifar10(
        num_repeats, output_path="cifar10_dsv_high_to_low"
    )

    print("\n--- 3/4 Running CIFAR-10 Standard Inception Curriculum ---")
    curriculum_cifar10_st_vgg(
        num_repeats, output_path="cifar10_curriculum"
    )

    print("\n--- 4/4 Running CIFAR-10 Vanilla Baseline ---")
    vanilla_cifar10_st_vgg(
        num_repeats, output_path="cifar10_vanilla"
    )

    print("\n--- Generating CIFAR-10 Comparison Plot ---")
    plot_all_results("cifar10", "stVGG")
 