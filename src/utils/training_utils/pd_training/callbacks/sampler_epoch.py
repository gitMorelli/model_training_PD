import lightning as L


class SamplerEpoch(L.Callback):
    """Keeps the pattern sampler's shared epoch counter in step with training
    (random_controls cycling and paired_control, where the case's control rotates across epochs).

    Lightning creates the train iterator, and persistent dataloader workers start prefetching,
    BEFORE on_train_start. So the counter is set:
      - when the callback is created: epoch 0, for a fresh run;
      - in on_load_checkpoint: the checkpoint's epoch, for a resumed run (this hook runs
        while the checkpoint is restored, before the iterator is created);
      - in on_train_start: trainer.current_epoch (a no-op when the above were right);
      - at the end of every epoch: the next epoch, before the workers start the next pass.
    """

    def __init__(self, sampler):
        super().__init__()
        self.sampler = sampler
        self.sampler.set_epoch(0)

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        self.sampler.set_epoch(int(checkpoint.get("epoch", 0)))

    def on_train_start(self, trainer, pl_module):
        self.sampler.set_epoch(trainer.current_epoch)

    def on_train_epoch_end(self, trainer, pl_module):
        self.sampler.set_epoch(trainer.current_epoch + 1)
