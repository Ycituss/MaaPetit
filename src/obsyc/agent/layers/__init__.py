"""Layered agent framework, running alongside the other tasks of the agent.

This package has what any task can use and that knows nothing of the game (take every name of it out, and what is
here still makes sense): the running task (``task``),
the basic operations (``l1``) and the little the upper layers have in common (``l2.closed_loop``: finding what to
click, and aiming again; ``l2.paging``: what a list says of itself that is turned page by page, and where a page
belongs; ``l3.coverage``: the way through it, and whether all of it was seen; ``l3.cards``: when to stop opening
cards that show no name; ``l4.task_params`` and ``l4.task_report``: how a task starts, reports and ends).

A feature is about one place of the game, what can be seen and done there, and is a package of its own with its
layers inside: ``obsyc.agent.cooking`` (the stove), ``backpack``, ``album``, ``crafting`` and ``neighbors``, the
smallest. Features do not use each other. What is the same in all of them is here when it is a way of looking,
clicking, turning pages or running a task, and in ``obsyc.agent.shared`` when it is about the game's items, the
account, or a picture that shows in more than one place. A feature uses ``shared``, and ``shared`` this package, never
the other way round.

Layers, each talking only to the one directly below it. The task alone is the same to all of them:

- ``wiring``: assembly entries, one per task. Registers the task and, per callback, only
  constructs and injects: one L1 adapter, the L2 and L3 objects over it, then calls L4.
- ``l4``: features. Task flows and planners. Only sees L3 objects and side services.
- ``l3``: states and macros. Questions asked per action, multi-step procedures
  that return done / failed (with a reason) / interrupted. Only sees L2 objects.
- ``l2``: combinations. Detections within one observation, closed-loop actions
  that watch the screen while they act, multi-frame confirmation. Only sees L1.
- ``l1``: basic operations. One observation (frame, viewport, validity), operators (OCR),
  commands (click, wheel, drag, wait) that report not sent / sent / uncertain. The adapter
  over ``Runtime`` (``l1.runtime_adapter``) is constructed only by ``wiring`` in these packages.

A task that is in no such package, with a ``Runtime`` of its own, uses this one and ``shared`` as well: it puts
``l1.runtime_adapter.RuntimeOps`` over its ``Runtime`` and hands that on. The layers of a feature are the feature's own.

The "stable edition" are the cooking tasks that the refactored ones replace. The packages use neither them nor the
modules only they use, and have their own copies of what they need from there; and those take nothing from here. So
they can be deleted as they are. Side services (game catalog, account records, the current account, logging,
configuration) are shared by both editions and never import a behaviour layer.

Each ported function names the stable-edition source it follows and the commit,
so later changes over there can be carried across.
"""
