"""What stays the same whatever a task is about, a module for each thing:

- the things of the game: which there are and where their icons are (``item_lists``, ``item_icons``), what is counted as a
  material and where all of it can be seen (``materials``), which thing a name means that was read (``item_names``), and
  which one a cell shows (``item_cell``, ``item_pictures``, ``item_matching``, ``seen_cells``, ``kept_pictures``);
- what shows in more than one place: the world with nothing open (``world_hud``), the phone (``phone``), the skip badge
  (``cutscene``), a dialogue (``dialogue``), the page 获得物品 (``reward_page``) and the backpack panel (``l2.backpack_panel``,
  ``backpack_tabs``, ``backpack_grid``). Those that know a screen by its words are handed what reads (``screen_text``);
- whose game it is (``current_account``), how a task reports what it has read of theirs (``l4.reading``), where their records
  are (``account_files``), what they have of each ingredient (``inventory``, in the file of ``backpack_record``), and what they have
  marked as collected (``marks``).

Any task of the agent uses these. They know no feature. The modules right in here say what is known, or what a picture
shows, and use no layer; those in a layer use ``obsyc.agent.layers``.
"""
