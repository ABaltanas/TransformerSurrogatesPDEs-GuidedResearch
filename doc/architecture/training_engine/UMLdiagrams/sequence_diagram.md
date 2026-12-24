# `TrainingEngine` — End-to-End Execution Sequence Diagram

Back to [architecture.md](../architecture.md) | See [state_diagram.md](./state_diagram.md) for lifecycle states.

```mermaid
sequenceDiagram
    autonumber
    actor Runner as CLI Script
    participant Engine as TrainingEngine
    participant BatchLoader as BatchLoader
    participant ModelWrapper as ModelWrapper
    participant LossEngine as LossEngine
    participant Optimizer as OptimizerController
    participant Checkpointer as CheckpointHandler
    participant Logger as TelemetryLogger

    Runner->>Engine: train(epochs, device, max_grad_norm)
    Engine->>ModelWrapper: get_torch_module()
    ModelWrapper-->>Engine: model.to(device)
    Engine->>BatchLoader: get_train_loader() / get_val_loader()

    loop Epoch Loop (epoch = start_epoch .. epochs)
        Engine->>Logger: start_epoch(epoch, epochs, total_batches)
        Note over Engine: model.train()

        loop Inner Batch Loop
            Engine->>BatchLoader: next(train_loader) [_collate_batch -> SurfVolBatch]
            BatchLoader-->>Engine: batch.to(device)

            Engine->>Optimizer: zero_grad()
            Engine->>ModelWrapper: forward(batch)
            ModelWrapper-->>Engine: raw_predictions {"surf_pred", "vol_pred"}

            Engine->>BatchLoader: reconstruct_predictions(raw_predictions, batch)
            BatchLoader-->>Engine: predictions {"displacements": (B, Nx, Ny, 2)}

            Engine->>LossEngine: compute(predictions, batch.targets, batch)
            LossEngine-->>Engine: (scalar_loss, loss_components)

            Engine->>Optimizer: step(scalar_loss, max_grad_norm)
            Note over Optimizer: backward(), clip_grad_norm_, step(), KillSwitch.check_step()
            Optimizer-->>Engine: grad_norm

            Engine->>Optimizer: record_step_budget(train_seconds, flops)
            Note over Engine,Optimizer: Accumulate elapsed_train_seconds & cumulative_flops; update Budget & budget KillSwitches

            Engine->>Logger: update_batch(batch_idx, loss_val, lr)
        end

        Note over Engine: _validate_epoch() [model.eval(), torch.no_grad()]
        loop Validation Loop
            Engine->>BatchLoader: next(val_loader)
            Engine->>ModelWrapper: forward(val_batch)
            Engine->>BatchLoader: reconstruct_predictions(val_raw_preds, val_batch)
            Engine->>LossEngine: compute(val_preds, val_batch.targets, val_batch)
        end

        Engine->>Optimizer: epoch_step(val_loss_total, train_loss_total)
        Note over Optimizer: Step SequentialLRScheduler & KillSwitch.check_epoch()

        alt KillSwitch raises StopIteration (Early Stop / Convergence / MinLR / WallClock / FLOPs)
            Engine->>Logger: end_epoch(..., elapsed_train_seconds, cumulative_flops)
            Engine->>Checkpointer: save(epoch, model, val_metrics, is_best, elapsed_train_seconds, cumulative_flops, ...)
            Note over Engine: Log early stop & break loop
        else Continue Training
            Engine->>Logger: end_epoch(..., elapsed_train_seconds, cumulative_flops)
            Engine->>Checkpointer: save(epoch, model, val_metrics, is_best, elapsed_train_seconds, cumulative_flops, ...)
        end
    end

    Engine->>Logger: close()
    Engine-->>Runner: execution_summary
```
