"""自动做菜 as a task: which dishes, how many of each, for whose account, when to stop, and what is said in the end.

- what is asked for: ``options`` (the settings), ``reserve`` and ``plan`` (with ``groups``), read with what the
  catalog says of dishes and ingredients (``cooking.recipe_facts``);
- what may be used of an ingredient, and why no more: ``limits``. Whoever cooks only asks it (``cooking.stock``);
- where a dish is made: ``places``. How, is the matter of that place (``stove.l4``, ``free.l4``), and what they have in common is
  ``dish.l4``;
- the dishes one after the other: ``plan_run``, and ``explore`` for what sets a run started to explore apart;
- what came of it, and what is told: ``result``;
- the start: ``auto_cook``.
"""
