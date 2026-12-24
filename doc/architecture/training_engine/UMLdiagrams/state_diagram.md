# `TrainingEngine` — UML State Transition Diagram

Back to [architecture.md](../architecture.md) | See [sequence_diagram.md](./sequence_diagram.md) for chronological method calls.

```mermaid
stateDiagram-v2
    [*] --> Uninitialized

    state "1. Initialization & Device Placement" as Initialization {
        [*] --> ContractValidation: issubclass(BATCH_TYPE, EXPECTED_BATCH_TYPE)
        ContractValidation --> HardwareBinding: model_wrapper.get_torch_module().to(device)
        HardwareBinding --> [*]
    }

    Uninitialized --> Initialization: TrainingEngine.__init__
    Initialization --> EpochLoop: TrainingEngine.train

    state "2. Epoch Lifecycle Loop" as EpochLoop {
        [*] --> EpochPreparation
        EpochPreparation --> BatchIteration: logger.start_epoch & model.train

        state "3. Batch Training Pipeline (Inner Loop)" as BatchIteration {
            [*] --> IngestionCollation
            IngestionCollation --> ForwardExecution: DataLoader -> batch_loader._collate_batch
            ForwardExecution --> OutputReconstruction: optimizer.zero_grad & model_wrapper.forward
            OutputReconstruction --> LossEvaluation: batch_loader.reconstruct_predictions -> loss_engine.compute
            LossEvaluation --> GradientOptimization: optimizer.step & record_step_budget (backward, clip, KillSwitch.check_step, step budgets)
            GradientOptimization --> LiveTelemetry: logger.update_batch
            LiveTelemetry --> IngestionCollation: Next batch
            LiveTelemetry --> [*]: Batches complete
        }

        BatchIteration --> ValidationState: TrainingEngine._validate_epoch

        state "4. Scientific Validation (Eval Mode)" as ValidationState {
            [*] --> DeactivateGradients
            DeactivateGradients --> InferencePass: model.eval & torch.no_grad
            InferencePass --> MetricAggregation: forward -> reconstruct_predictions -> loss_engine.compute
            MetricAggregation --> [*]
        }

        ValidationState --> LearningRateScheduling: optimizer.epoch_step (SequentialLRScheduler & KillSwitch.check_epoch)
        LearningRateScheduling --> EpochTelemetryReporting: logger.end_epoch
        EpochTelemetryReporting --> CheckpointEvaluation: checkpointer.save
        CheckpointEvaluation --> EpochPreparation: Next epoch (epoch < total_epochs)
        CheckpointEvaluation --> [*]: Final epoch or KillSwitch StopIteration
    }

    EpochLoop --> PipelineCompletion: Loop terminated
    PipelineCompletion --> [*]: logger.close & return summary
```
