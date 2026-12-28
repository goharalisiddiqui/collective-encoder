#!/usr/bin/env python3
"""Command-line interface for the collective encoder package."""

import argparse
import sys


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """
    Add common arguments (like --config and --debug) to an argparse parser.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser to modify.
    """
    parser.add_argument('--config', '-c', required=True, type=str,
                        help='Path to configuration YAML file')
    parser.add_argument('--debug', action='store_true',
                        help='Run in debug mode')


def _run_train(args: argparse.Namespace) -> None:
    """
    Execute the training command.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    """
    from collective_encoder.trainer import main as engine_main
    original_argv = sys.argv.copy()
    try:
        sys.argv = ['collective-encoder-train', '--config', args.config]
        if args.debug:
            sys.argv.append('--debug')
        engine_main()
    finally:
        sys.argv = original_argv


def _run_prepare_dmod(args: argparse.Namespace) -> None:
    """
    Execute the prepare datamodule command.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    """
    from collective_encoder.prepare_dmod import main as prepare_dmod_main
    original_argv = sys.argv.copy()
    try:
        sys.argv = ['collective-encoder-prepare_dmod', '--config', args.config]
        if args.debug:
            sys.argv.append('--debug')
        prepare_dmod_main()
    finally:
        sys.argv = original_argv

def _run_test(args: argparse.Namespace) -> None:
    """
    Execute the testing command.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    """
    from collective_encoder.tester import main as tester_main
    original_argv = sys.argv.copy()
    try:
        sys.argv = ['collective-encoder-test', '--config', args.config]
        if args.debug:
            sys.argv.append('--debug')
        tester_main()
    finally:
        sys.argv = original_argv


def _run_sweep(args: argparse.Namespace) -> None:
    """
    Execute the hyperparameter sweep command.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    """
    from collective_encoder.sweep.runner import (
        main as sweep_main,
    )
    original_argv = sys.argv.copy()
    try:
        cmd = ['collective-encoder-sweep', '--config', args.config]
        if args.debug:
            cmd.append('--debug')
        if getattr(args, 'base_train_config', None) is not None:
            cmd.extend(['--base-train-config', str(args.base_train_config)])
        if getattr(args, 'n_trials', None) is not None:
            cmd.extend(['--n-trials', str(args.n_trials)])
        if getattr(args, 'timeout', None) is not None:
            cmd.extend(['--timeout', str(args.timeout)])
        if getattr(args, 'executor', None) is not None:
            cmd.extend(['--executor', str(args.executor)])
        if getattr(args, 'slurm_header_file', None) is not None:
            cmd.extend(['--slurm-header-file', str(args.slurm_header_file)])
        if getattr(args, 'slurm_poll_interval', None) is not None:
            cmd.extend(['--slurm-poll-interval', str(args.slurm_poll_interval)])
        if getattr(args, 'n_jobs', None) is not None:
            cmd.extend(['--n-jobs', str(args.n_jobs)])
        if getattr(args, 'storage', None) is not None:
            cmd.extend(['--storage', str(args.storage)])
        if getattr(args, 'plot_only', False):
            cmd.append('--plot-only')
        if getattr(args, 'dashboard', False):
            cmd.append('--dashboard')
        if getattr(args, 'port', None) is not None:
            cmd.extend(['--port', str(args.port)])
        sys.argv = cmd
        sweep_main()
    finally:
        sys.argv = original_argv


def main_train() -> None:
    """
    Entry point for the collective-encoder-train command.
    """
    parser = argparse.ArgumentParser(
        description="Train a collective encoder model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    _add_common_args(parser)
    _run_train(parser.parse_args())


def main_prepare_dmod() -> None:
    """
    Entry point for the collective-encoder-prepare_dmod command.
    """
    parser = argparse.ArgumentParser(
        description="Prepare data module for collective encoder",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    _add_common_args(parser)
    _run_prepare_dmod(parser.parse_args())

def main_test() -> None:
    """
    Entry point for the collective-encoder-test command.
    """
    parser = argparse.ArgumentParser(
        description="Test a collective encoder model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    _add_common_args(parser)
    _run_test(parser.parse_args())


def main_sweep() -> None:
    """
    Entry point for the collective-encoder-sweep command.
    """
    from collective_encoder.sweep.runner import (
        main as sweep_main,
    )
    sweep_main()


def main() -> None:
    """
    Main entry point that dispatches to subcommands.
    """
    parser = argparse.ArgumentParser(
        description="Collective Encoder: ML framework for molecular dynamics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    train_parser = subparsers.add_parser('train', help='Train a model')
    _add_common_args(train_parser)
    train_parser.set_defaults(func=_run_train)

    prepare_parser = subparsers.add_parser('prepare', help='Prepare data module')
    _add_common_args(prepare_parser)
    prepare_parser.set_defaults(func=_run_prepare_dmod)

    test_parser = subparsers.add_parser('test', help='Test a model')
    _add_common_args(test_parser)
    test_parser.set_defaults(func=_run_test)

    sweep_parser = subparsers.add_parser('sweep', help='Run hyperparameter sweep study with Optuna')
    _add_common_args(sweep_parser)
    sweep_parser.add_argument('--base-train-config', type=str, default=None, help='Override path to baseline training YAML config')
    sweep_parser.add_argument('--n-trials', '-n', type=int, default=None, help='Number of trials')
    sweep_parser.add_argument('--timeout', type=int, default=None, help='Maximum execution time in seconds')
    sweep_parser.add_argument('--executor', type=str, choices=['local', 'slurm'], default=None, help='Execution backend')
    sweep_parser.add_argument('--slurm-header-file', type=str, default=None, help='Slurm header file')
    sweep_parser.add_argument('--slurm-poll-interval', type=int, default=None, help='Slurm poll interval in seconds')
    sweep_parser.add_argument('--n-jobs', '-j', type=int, default=None, help='Number of parallel workers / Slurm jobs')
    sweep_parser.add_argument('--storage', type=str, default=None, help='Override database storage URI (e.g. sqlite:///study.db)')
    sweep_parser.add_argument('--plot-only', action='store_true', help='Generate plots without running trials')
    sweep_parser.add_argument('--dashboard', action='store_true', help='Launch optuna-dashboard')
    sweep_parser.add_argument('--port', type=int, default=8080, help='Port for optuna-dashboard')
    sweep_parser.set_defaults(func=_run_sweep)

    args = parser.parse_args()

    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
