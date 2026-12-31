"""How much there is of each ingredient, how much of it may be used, and what is left: for the slots, whoever makes a dish and the
plans alike, and below all of them.

- ``units``: what is counted. One way to say which units are meant, what a stack holds and what went into a cook.
- ``allowance``: what may be used. Whoever orders a cook hands down an ``Allowance`` for each ingredient; the others ask it and learn no
  reason. The reasons are the plans' (``cooking.plans.l4.limits``).
- ``shares``: how the slots of a dish share what may be used.
- ``refill``: what the game puts into a slot again after a round, by itself.
- ``ledger``: what a run knows: what it saw and what it used, and the rest from the account's record.

Nothing here looks at the screen, opens a record or decides what to cook.
"""
