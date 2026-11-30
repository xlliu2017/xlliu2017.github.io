/* Only stage things the speaker actually compares or traces. Keep geometry in flow. */
window.presenterBuilds = {
  'design-or-identify': [['.impact-question']],
  'scale-and-slope': [['.slope-result']],
  'appendix-hano': [['.hano-evidence figure:nth-child(2)', '.hano-meaning > :last-child']],
  'two-grid-bar': [['.u-trace:nth-child(2) svg', '.u-trace:nth-child(2) figcaption', '.u-split-rule > :first-child'], ['.u-trace:nth-child(3) svg', '.u-trace:nth-child(3) figcaption', '.u-split-rule > :last-child']],
  'mgno-layer': [['.mg-up span']],
  'self-composition': [['.loop-pass-1'], ['.loop-pass-2'], ['.loop-pass-3']],
  'train-and-unroll': [['.tu-plan td:nth-child(3) .tu-chain'], ['.tu-plan td:nth-child(4) .tu-chain']],
  'gb-merger-animation': [['.gb-controls'], ['figcaption', '.gb-small']],
  'gb-breakup-animation': [['.gb-controls'], ['figcaption', '.gb-small']],
  'solver-check': [['.m-loopback', '.m-cols .equation']],
  'adaptive-coarse-space': [['.mc17-coarser'], ['.mc17-reads'], ['.mc17-return-tag'], ['.mc17-next-run']],
  'ultrasound-solve': [['.u-bars > :last-child', '.m-take']],
  'diff-ano-mechanism': [['.dps-chain'], ['.inverse-pair > figure:nth-child(2)'], ['.cc-direct', '.pull-saved']],
};
window.presenterMotion = {
  'appendix-hano': {'.hano-evidence figure:nth-child(2)': 'zoom'},
};
