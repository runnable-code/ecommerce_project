"""训练观测：记录每个 epoch 的耗时、步数、loss、评估指标与收敛判断。

产物：
- ``metrics.jsonl``：逐事件记录（train_begin / epoch_begin / log / evaluate /
  epoch_end / train_end），适合逐条复盘。
- ``training_report.json``：结构化汇总，适合直接看结论。

收敛判断是启发式：以 ``eval_loss`` 为准，连续 ``patience`` 次评估都没有
超过 ``min_delta`` 的改善，就认为已经收敛。没有 eval 时退化为 epoch 平均
训练 loss 的平台判断。
"""

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import TrainerCallback


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


class TrainingMetricsCallback(TrainerCallback):
    def __init__(
        self,
        *,
        output_dir: str | Path,
        run_name: str,
        train_size: int,
        eval_size: int = 0,
        config: dict[str, Any] | None = None,
        min_delta: float = 1e-4,
        patience: int = 2,
    ):
        self.output_dir = Path(output_dir)
        self.run_name = run_name
        self.train_size = train_size
        self.eval_size = eval_size
        self.config = config or {}
        self.min_delta = float(min_delta)
        self.patience = int(patience)

        self._metrics_path = self.output_dir / "metrics.jsonl"
        self._report_path = self.output_dir / "training_report.json"
        self._file = None

        self._started_at = ""
        self._train_start = 0.0
        self._epoch_start = 0.0
        self._epoch_start_step = 0
        self._peak_memory: dict[str, float] = {}
        self._epoch_losses: list[float] = []
        self._epochs: list[dict[str, Any]] = []
        self._evaluations: list[dict[str, Any]] = []
        self._logs: list[dict[str, Any]] = []
        self._effective_batch_size = 0
        self._steps_per_epoch = 0
        self._total_steps = 0

    # ------------------------------------------------------------------ io
    def _write(self, payload: dict[str, Any]) -> None:
        if self._file is None:
            return
        clean = {key: _clean(value) for key, value in payload.items()}
        self._file.write(json.dumps(clean, ensure_ascii=False) + "\n")
        self._file.flush()

    # ------------------------------------------------------------- callback
    def on_train_begin(self, args, state, control, **kwargs):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._file = self._metrics_path.open("w", encoding="utf-8", newline="\n")
        self._started_at = _now_iso()
        self._train_start = time.perf_counter()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

        self._effective_batch_size = (
            int(args.per_device_train_batch_size)
            * int(args.gradient_accumulation_steps)
            * int(getattr(args, "world_size", 1))
        )
        self._steps_per_epoch = math.ceil(self.train_size / max(1, self._effective_batch_size))
        self._total_steps = int(state.max_steps)

        hardware = self._hardware_info()
        model_info = {
            "name": self.config.get("model_name"),
            "max_length": getattr(args, "max_length", None),
            "lora": self.config.get("lora"),
        }
        hyperparameters = {
            "num_train_epochs": getattr(args, "num_train_epochs", None),
            "max_steps": getattr(args, "max_steps", None),
            "per_device_train_batch_size": int(args.per_device_train_batch_size),
            "per_device_eval_batch_size": int(getattr(args, "per_device_eval_batch_size", 0)),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "effective_batch_size": self._effective_batch_size,
            "learning_rate": getattr(args, "learning_rate", None),
            "weight_decay": getattr(args, "weight_decay", None),
            "lr_scheduler_type": getattr(args, "lr_scheduler_type", None),
            "warmup_steps": getattr(args, "warmup_steps", None),
            "bf16": getattr(args, "bf16", None),
            "fp16": getattr(args, "fp16", None),
            "gradient_checkpointing": getattr(args, "gradient_checkpointing", None),
            "seed": getattr(args, "seed", None),
            "beta": getattr(args, "beta", None),
        }
        data_info = {
            "train_size": self.train_size,
            "eval_size": self.eval_size,
            "steps_per_epoch": self._steps_per_epoch,
            "total_steps": self._total_steps,
        }

        self._write(
            {
                "event": "train_begin",
                "run_name": self.run_name,
                "started_at": self._started_at,
                "hardware": hardware,
                "model": model_info,
                "data": data_info,
                "hyperparameters": hyperparameters,
            }
        )

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._epoch_start = time.perf_counter()
        self._epoch_start_step = int(state.global_step)
        self._epoch_losses = []
        self._write(
            {
                "event": "epoch_begin",
                "epoch": state.epoch,
                "step": int(state.global_step),
                "started_at": _now_iso(),
            }
        )

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        record = {
            "event": "log",
            "step": int(state.global_step),
            "epoch": state.epoch,
            "logged_at": _now_iso(),
            **{key: _clean(value) for key, value in logs.items()},
        }
        self._logs.append(record)
        if "loss" in logs:
            try:
                self._epoch_losses.append(float(logs["loss"]))
            except (TypeError, ValueError):
                pass
        self._write(record)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics:
            return
        record = {
            "event": "evaluate",
            "step": int(state.global_step),
            "epoch": state.epoch,
            "evaluated_at": _now_iso(),
            **{key: _clean(value) for key, value in metrics.items()},
        }
        self._evaluations.append(record)
        if self._epochs:
            self._epochs[-1]["eval"] = {
                key: _clean(value) for key, value in metrics.items()
            }
        self._write(record)

    def on_epoch_end(self, args, state, control, **kwargs):
        duration = time.perf_counter() - self._epoch_start
        steps = int(state.global_step) - self._epoch_start_step
        avg_loss = (
            sum(self._epoch_losses) / len(self._epoch_losses)
            if self._epoch_losses
            else None
        )
        record = {
            "event": "epoch_end",
            "epoch": state.epoch,
            "step": int(state.global_step),
            "steps": steps,
            "duration_seconds": round(duration, 3),
            "avg_train_loss": round(avg_loss, 6) if avg_loss is not None else None,
            "samples_per_second": round(steps * self._effective_batch_size / duration, 2) if duration else None,
            "steps_per_second": round(steps / duration, 4) if duration else None,
            "ended_at": _now_iso(),
        }
        self._epochs.append(record)
        self._write(record)

    def on_train_end(self, args, state, control, **kwargs):
        total_duration = time.perf_counter() - self._train_start
        convergence = self._analyze_convergence()
        best_eval = self._best_evaluation()
        self._peak_memory = self._peak_memory_info()

        report = {
            "run_name": self.run_name,
            "started_at": self._started_at,
            "ended_at": _now_iso(),
            "total_duration_seconds": round(total_duration, 3),
            "hardware": self._hardware_info(),
            "model": {
                "name": self.config.get("model_name"),
                "max_length": getattr(args, "max_length", None),
                "lora": self.config.get("lora"),
            },
            "data": {
                "train_size": self.train_size,
                "eval_size": self.eval_size,
                "effective_batch_size": self._effective_batch_size,
                "steps_per_epoch": self._steps_per_epoch,
                "total_steps": self._total_steps,
            },
            "hyperparameters": {
                "num_train_epochs": getattr(args, "num_train_epochs", None),
                "max_steps": getattr(args, "max_steps", None),
                "per_device_train_batch_size": int(args.per_device_train_batch_size),
                "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
                "learning_rate": getattr(args, "learning_rate", None),
                "bf16": getattr(args, "bf16", None),
                "gradient_checkpointing": getattr(args, "gradient_checkpointing", None),
                "seed": getattr(args, "seed", None),
                "beta": getattr(args, "beta", None),
            },
            "epochs": self._epochs,
            "evaluations": self._evaluations,
            "best_evaluation": best_eval,
            "convergence": convergence,
            "final_train_loss": self._logs[-1].get("loss") if self._logs else None,
            "gpu_peak_memory": self._peak_memory,
        }

        self._report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._write(
            {
                "event": "train_end",
                "ended_at": report["ended_at"],
                "total_duration_seconds": report["total_duration_seconds"],
                "convergence": convergence,
                "gpu_peak_memory": self._peak_memory,
            }
        )
        if self._file is not None:
            self._file.close()
            self._file = None

        self._print_summary(report)

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _hardware_info() -> dict[str, Any]:
        info: dict[str, Any] = {}
        try:
            import torch

            info["torch"] = torch.__version__
            info["cuda_available"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                info["gpu_count"] = torch.cuda.device_count()
                info["gpu_name"] = props.name
                info["gpu_total_memory_gb"] = round(props.total_memory / 1024**3, 2)
                info["gpu_compute_capability"] = f"{props.major}.{props.minor}"
        except Exception as exc:  # 训练环境异常时也不影响报告生成
            info["error"] = str(exc)

        for module_name in ("transformers", "trl", "peft", "datasets"):
            try:
                module = __import__(module_name)
                info[module_name] = getattr(module, "__version__", "unknown")
            except Exception:
                info[module_name] = "not-installed"
        return info

    @staticmethod
    def _peak_memory_info() -> dict[str, float]:
        info: dict[str, float] = {}
        try:
            import torch

            if torch.cuda.is_available():
                info["allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
                info["reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1024**3, 2)
        except Exception:
            pass
        return info

    def _best_evaluation(self) -> dict[str, Any] | None:
        if not self._evaluations:
            return None
        return min(self._evaluations, key=lambda item: item.get("eval_loss", float("inf")))

    def _analyze_convergence(self) -> dict[str, Any]:
        if self._evaluations:
            history = [
                {
                    "epoch": item.get("epoch"),
                    "step": item.get("step"),
                    "eval_loss": item.get("eval_loss"),
                }
                for item in self._evaluations
                if "eval_loss" in item
            ]
            if history:
                best = min(history, key=lambda item: item["eval_loss"])
                best_index = history.index(best)
                plateau = 0
                for item in history[best_index + 1:]:
                    if best["eval_loss"] - item["eval_loss"] > self.min_delta:
                        break
                    plateau += 1
                return {
                    "metric": "eval_loss",
                    "best_eval_loss": best["eval_loss"],
                    "best_epoch": best["epoch"],
                    "best_step": best["step"],
                    "min_delta": self.min_delta,
                    "patience": self.patience,
                    "plateau_evaluations": plateau,
                    "converged": plateau >= self.patience,
                    "history": history,
                }

        losses = [
            {"epoch": item.get("epoch"), "avg_train_loss": item.get("avg_train_loss")}
            for item in self._epochs
            if item.get("avg_train_loss") is not None
        ]
        if not losses:
            return {"metric": None, "converged": False, "reason": "no loss records"}

        best = min(losses, key=lambda item: item["avg_train_loss"])
        best_index = losses.index(best)
        plateau = 0
        for item in losses[best_index + 1:]:
            if best["avg_train_loss"] - item["avg_train_loss"] > self.min_delta:
                break
            plateau += 1
        return {
            "metric": "avg_train_loss",
            "best_avg_train_loss": best["avg_train_loss"],
            "best_epoch": best["epoch"],
            "min_delta": self.min_delta,
            "patience": self.patience,
            "plateau_epochs": plateau,
            "converged": plateau >= self.patience,
            "history": losses,
        }

    def _print_summary(self, report: dict[str, Any]) -> None:
        print("\n" + "=" * 72)
        print(f"训练报告 / {report['run_name']}")
        print("=" * 72)
        hardware = report.get("hardware", {})
        print(f"GPU          : {hardware.get('gpu_name', 'unknown')} "
              f"({hardware.get('gpu_total_memory_gb', '?')} GB)")
        print(f"数据         : train={report['data']['train_size']} "
              f"eval={report['data']['eval_size']}")
        print(f"训练规模     : {report['hyperparameters'].get('num_train_epochs')} epochs, "
              f"{report['data']['steps_per_epoch']} steps/epoch, "
              f"{report['data']['total_steps']} total steps")
        print(f"总耗时       : {report['total_duration_seconds']:.1f}s")
        if report.get("gpu_peak_memory"):
            peak = report["gpu_peak_memory"]
            print(f"峰值显存     : allocated={peak.get('allocated_gb')} GB, "
                  f"reserved={peak.get('reserved_gb')} GB")
        print("-" * 72)
        for epoch in report["epochs"]:
            eval_loss = (epoch.get("eval") or {}).get("eval_loss")
            eval_text = f", eval_loss={eval_loss}" if eval_loss is not None else ""
            print(
                f"epoch {epoch.get('epoch')}: {epoch.get('duration_seconds')}s, "
                f"{epoch.get('steps')} steps, avg_train_loss={epoch.get('avg_train_loss')}"
                f"{eval_text}"
            )
        print("-" * 72)
        convergence = report["convergence"]
        if convergence.get("metric") == "eval_loss":
            print(
                f"最佳 eval_loss: {convergence.get('best_eval_loss')} "
                f"(epoch={convergence.get('best_epoch')}, step={convergence.get('best_step')})"
            )
        elif convergence.get("metric") == "avg_train_loss":
            print(
                f"最佳 avg_train_loss: {convergence.get('best_avg_train_loss')} "
                f"(epoch={convergence.get('best_epoch')})"
            )
        print(f"是否收敛     : {convergence.get('converged')} "
              f"(patience={self.patience}, min_delta={self.min_delta})")
        print(f"指标明细     : {self._metrics_path}")
        print(f"汇总报告     : {self._report_path}")
        print("=" * 72 + "\n")
