import { describe, expect, it } from 'vitest';
import {
  Controller,
  FIRST_WAIT_MS,
  LONGEST_WAIT_MS,
  MAX_LOST_WARMING_UP,
  WARMUP_FRAMES,
  WINDOW,
} from '../src/controller';

const FRAME = 1000 / 30;

/** Feed frames until the phase changes. Returns the time and the number of frames. */
function play(controller: Controller, now: number, isLost: (i: number) => boolean, limit = 1000) {
  const { phase } = controller;
  let count = 0;
  while (controller.phase === phase && count < limit) controller.frame(isLost(count++), (now += FRAME));
  return { now, count };
}

function goLive(controller: Controller, now = 0): number {
  expect(controller.wantsTrial(now)).toBe(true);
  controller.trialDone(FRAME, FRAME, now);
  expect(controller.phase).toBe('shadow');
  const end = play(controller, now, (i) => i < 5);
  expect(controller.phase).toBe('live');
  expect(end.count).toBe(WARMUP_FRAMES + WINDOW);
  return end.now;
}

describe('controller', () => {
  it('goes live after a shadow phase, forgiving losses while the GPU warms up', () => {
    goLive(new Controller());
  });

  it.each([
    ['a failed measurement', null, FRAME],
    ['a zero, which would look infinitely fast', 0, FRAME],
    ['NaN', NaN, FRAME],
    ['an unknown frame rate', 5, NaN],
    ['a hopelessly slow GPU', FRAME * 6, FRAME],
  ])('does not even start the shadow phase on %s', (_, ms, frameMs) => {
    const controller = new Controller();
    expect(controller.hasFailed).toBe(false);
    controller.trialDone(ms, frameMs, 0);
    expect(controller.phase).toBe('plain');
    expect(controller.hasFailed).toBe(true);
    expect(controller.wantsTrial(FIRST_WAIT_MS - 1)).toBe(false);
    expect(controller.wantsTrial(FIRST_WAIT_MS)).toBe(true);
  });

  it('leaves the shadow phase quickly when the GPU cannot keep up', () => {
    const controller = new Controller();
    controller.trialDone(FRAME, FRAME, 0);
    expect(play(controller, 0, () => true).count).toBe(MAX_LOST_WARMING_UP + 1);
    expect(controller.phase).toBe('plain');
  });

  it('survives a few lost frames but rolls back when many are lost', () => {
    const controller = new Controller();
    const now = goLive(controller);
    play(controller, now, (i) => i % 15 === 0);
    expect(controller.phase).toBe('live');
    play(controller, now, (i) => i % 3 === 0);
    expect(controller.phase).toBe('plain');
  });

  it('waits longer after every rollback, up to a limit', () => {
    const controller = new Controller();
    let now = 0;
    const waits: number[] = [];
    for (let round = 0; round < 9; round++) {
      now = play(controller, goLive(controller, now), () => true).now;
      let wait = 0;
      while (!controller.wantsTrial(now + wait)) wait += 1000;
      waits.push(wait);
      now += wait;
    }
    expect(waits.slice(0, 3)).toEqual([FIRST_WAIT_MS, FIRST_WAIT_MS * 2, FIRST_WAIT_MS * 4]);
    expect(waits[8]).toBe(LONGEST_WAIT_MS);
  });
});
