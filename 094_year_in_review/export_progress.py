"""Estimate remaining wall time from media progress and measured encoding rates."""
import time


class ExportProgress:
    def __init__(self, tasks, pixels, progress, timing, clock=time.monotonic, started=None):
        self.tasks = tasks
        self.progress = progress
        self.timing = timing
        self.clock = clock
        self.started = clock() if started is None else started
        scale = max(.08, pixels / (1920 * 1080))
        # Initial CPU estimates; replaced by measurements during this export.
        self.rates = {kind: rate * scale for kind, rate in
                      {'still': .18, 'animation': 2.5, 'clip': .65, 'join': .04}.items()}
        self.weights = [duration * self.rates[kind] + .25 for kind, duration in tasks]
        self.index = -1
        self.fraction = 0
        self.stage_started = self.started
        self.last_update = float('-inf')
        self.message = ''

    @property
    def duration(self):
        return self.tasks[self.index][1]

    def begin(self, message):
        now = self.clock()
        if self.index >= 0:
            kind, duration = self.tasks[self.index]
            measured = max(.001, (now - self.stage_started - .25) / duration)
            self.rates[kind] = measured
        self.index += 1
        self.stage_started = now
        self.fraction = 0
        self.message = message
        self.update(0, force=True)

    def update(self, fraction, force=False):
        self.fraction = max(self.fraction, min(1, max(0, fraction)))
        now = self.clock()
        if not force and now - self.last_update < .5:
            return
        self.last_update = now
        elapsed_stage = now - self.stage_started
        kind, duration = self.tasks[self.index]
        rates = dict(self.rates)
        if self.fraction >= .05 and elapsed_stage > .25:
            measured = max(.001, (elapsed_stage - .25) / (duration * self.fraction))
            blend = min(1, self.fraction * 2)
            rates[kind] = rates[kind] * (1 - blend) + measured * blend
        stage_cost = duration * rates[kind] + .25
        if self.fraction:
            current_left = stage_cost * (1 - self.fraction)
        else:
            current_left = max(stage_cost - elapsed_stage, stage_cost * .1)
        remaining = current_left + sum(d * rates[k] + .25 for k, d in self.tasks[self.index + 1:])
        completed = sum(self.weights[:self.index]) + self.weights[self.index] * self.fraction
        self.progress(min(99, int(100 * completed / sum(self.weights))), self.message)
        self.timing(max(0, now - self.started), max(0, remaining))
