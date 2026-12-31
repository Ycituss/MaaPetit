# 代码放在哪里：客户端和智能体的分层

改客户端的页面，或者智能体里分层的任务之前，来这里查。不用通读：搜关键词，读那一行。先读 `AGENTS.md`，它是这一页的开头。

智能体部分按层实现，和现有代码并存：一个功能一个包，它的层、识别、资料和记录都在包里；不管哪个功能都用得上的在 `agent/layers/` 和 `agent/shared/`，智能体的每个任务都能用，在不在这些包里都一样。写之前先看四处：新文件放哪，要改的事归谁，有没有现成的，用哪个词。

## 一个新文件放哪

按它说的是什么放，不看谁先用到，也不看现在有几个人用。从上往下问，第一个答「是」的就是。

一处自己的东西，后来第二处也要用，由第二个要用的人挪到这张单子说的地方：先单独开一个只搬不改的 PR，再开用它的那个。不从别的包和页面里引用，也不抄一份。

一个新功能常常几样都要做。先拆成这四样，再各自去找放哪：

| 先问 | 归谁 | 例子：哪些店在卖这件家具，去掉我有的，说做得了几件，点一下加进愿望单 |
| --- | --- | --- |
| 谁去取？要跑任务、上网，或者读存下的，才知道 | 跑任务的在 `flows/`，上网的在 `services/`，读存下的在那份记录自己的文件。取来的说清是谁的、什么时候的；没取到不等于没有 | 今天谁的店在卖：`services/shopOffersService.ts`。我有哪些：`records/marks/useHandbookMarks.ts`；有多少材料：`records/inventory/backpackStore.ts` |
| 谁来定？东西都取来了：挑哪些，够不够，算不算 | 只看东西是什么样的在 `catalog/`，要看玩家的在 `records/` 里只算的文件；要用的都由调用的人交给它 | 用什么材料做：`catalog/furnitureCatalog.ts`。做得了几件，说不准的照说：`records/crafts/craftsFromStock.ts` |
| 谁能改？改的是谁的哪一份，没存下怎么办 | 那份记录自己的文件；别处只说要改什么 | 加进去，移出来：`records/wishlist/wishlistStore.ts` 的 `change` |
| 谁来显示？ | 哪一页都一样的在 `components/items/`，这一页怎么摆在 `features/`。只显示答案，不再算一遍 | 「想要」按钮：`components/items/WishButton.tsx`。列表怎么摆：`features/furniture-clothing/` |

再把它们接起来。要用到两个以上模块、又会改玩家存着的东西的，在 `flows/` 里接，一件事一个文件，几个页面用都一样。什么也不改、只是得出一个答案的，由管它的模块算，哪怕只有一个页面、一个 flow 在问：它们把事实交给它，页面把答案摆出来，flow 照着去做。这样不跑那件事也能单独测。

要几个模块的事实才定得了的，只在一处定，写成一个函数，在管这个问题的 `records/` 模块里，不在 flow 里。别的模块只交出事实，不替它先减掉什么。再做一次会不会多，由存的那个模块保证。例如今天的礼物还缺几件家具：一共要几件（`giftPieces`），背包里拿得出几件（`spareCount`），队列里排了几件（`queuedPieces`），在 `records/giftPlan/` 一处相减，有一样说不准，答案就是不知道。相减得出的只给玩家看：制作队列只管「至少排这么多件」（`atLeast`），交给它的是一共要做几件，先减掉已经排的就会少做；再说一次也不会多。队列是这台设备上几个账号共用的，里面的不一定都是给这个账号做的。

接起来的有三种，会因为不同的事而改，所以分开放：不管哪个任务都一样的跑法，在 `runs/`；把读到的一份收进记录，在主机端的 `scan_reports.rs`；要办成的一件事，在 `flows/`，一件事一个文件。

客户端，哪个页面都一样，在 `client/src/`：

| 问 | 放 | 例子 |
| --- | --- | --- |
| 和游戏、和玩家的记录都没有关系，换个程序也用得上吗？ | 控件放 `components/ui/`，React 的 hook 放 `hooks/`，别的放 `utils/` | 弹窗，防抖，算百分比 |
| 说的是游戏里的东西，而且换一个玩家来问，答案也一样吗：有哪些，什么样，照条件怎么挑？ | `catalog/`，里面没有 React，也没有状态 | 菜谱，染发配方，友邻喜欢什么 |
| 是要办成的一件事吗：在游戏里跑一个任务，或者用到两个以上模块、又会改玩家存着的东西？ | `flows/`，一件事一个文件，几个页面用都一样 | 扫描背包，同步万象收藏，按队列做家具 |
| 是玩家自己的东西（有什么、做到哪了、想要什么）怎么存、怎么读、怎么改，或者照着它们一算就知道的吗？它们当参数传进来也算。 | `records/` | 背包，收集标记，今天给谁送什么 |
| 说的是自动流里的任务本身吗：它有哪些选项，怎么检查，旧版存下的怎么换，怎么交给一次运行？ | `tasks/` | 选项的默认值，填的合不合格，变成一次运行的参数 |
| 是不管跑哪个任务都一样的吗：怎么开始、停下、收尾，报告怎么读，刷新后怎么接着看？ | `runs/` | 扫描怎么跑，会写报告的任务怎么跑 |
| 是程序自己的设置，或者它现在怎样（连着哪个窗口、有哪些自动流、日志里写了什么）：怎么存、怎么读、怎么改吗？ | `stores/` | 主题和语言，配置文件，完整性校验的结果 |
| 要问主机端、要上网、要动游戏窗口才做得了，或者不管开着哪一页都在后台做着的吗？ | `services/` | 查哪些店在卖，连接游戏窗口，发通知，检查更新 |
| 是任务的一个选项怎么显示、怎么填吗？ | `components/options/` | 选项的编辑器，录一个按键，移动的步骤 |
| 是一样东西怎么显示，或者能对它做什么，和在哪个页面上没有关系吗？ | `components/items/` | 图标和件数，「想要」按钮，点名字弹出的小卡 |
| 剩下的是一个页面自己的吗：有哪些页签，列表和它的卡片、详情、面板怎么摆？ | `features/` 下这个页面的文件夹 | 菜谱列表，礼物推荐的面板 |

`records/` 里一个文件夹是一个模块，文件都放在说的是它的那个模块里，不直接放在 `records/` 下；哪个模块的事都不是，就自成一个。`flows/` 在 `records/` 和 `runs/` 前面问，因为接起来的一件事，只看其中一半都像是那一半的：扫描背包既要跑任务，又要动背包的记录。

筛选和计算也照这几问放，哪怕只有一个页面在用。条件只说东西是什么样的，在 `catalog/`，例如 `catalog/recipes.ts` 的 `filterRecipes`；要看玩家学会没有、食材够不够的，在 `records/`，例如 `records/recipeFilters/recipeFilters.ts`。还要用到任务扫到的、网上查到的也一样：查在 `services/`，算在 `records/`，例如 `records/wishlist/wishShops.ts`。拿不准是 `components/items/` 还是页面自己的，先放页面，第二个页面要用时再搬下来。

`records/` 的一个模块，别处只走它的两个口子：`index` 是给它值、它给答案的，和类型；`store` 是读和存的，引用了它，一眼看得出会动存档。`tasks/`、`runs/` 和 `catalog/flowerLayout/` 各是一个模块，只有 `index` 一个口子。这个 `tasks/` 在 `client/src/` 里，不是仓库根目录写任务清单的那个。模块之间只往一个方向用，绕过第三个也不行。会写的口子自己说清三样：改成什么，再叫一次会怎样，没存下时留下什么；看名字就知道的不用写。改的都从现在存着的改起，只说怎么改，不把页面上拿着的整份存回去：别的页面刚改的，这一页可能还没看到，一存就盖掉了。

方向是从算出来的往下，到只说「是什么样」的：大家都靠着的 `account`、`device`、`reading`，和每个存着一份账号记录的模块（用了 `createAccountRecordStore` 的），例如 `inventory`、`neighbors`。它们不去看别的记录里有什么，所以别的模块都能来问它们，只想知道一件事的也不会多带上别的。新加一种记录，它的模块自己就算在内，`client/tests/layers.test.ts` 认得出来，不用另外登记。要几份合起来算的，在它们上面自成一个模块：`records/cooking` 记着会做哪些菜、熟练到哪，够不够做一份还要看库存，所以是 `records/recipeStatus`；`records/neighbors` 说一位友邻的喜好解锁了哪些、今天送过没有，送什么还要看背包和会做的菜，所以是 `records/giftPlan`。只有页面在问的在最上面，例如菜谱列表怎么筛（`records/recipeFilters`）：加一个条件时，哪个模块都问得到，自动做菜的方案也行。

只想用一样，却带上一大串，说明那个模块切大了，把要用的那一样在它下面自成一个。主界面尤其是，它一打开就要用的，每个玩家都在等：任务列表只要知道一个选项写着几道菜，问的是 `records/cookingOption`，不是 `records/cookingPlan`，后面那个会把菜谱和每道菜的状态一起带进来。

`records/` 里，名字以 `Store`、`Record` 结尾和 `use` 开头的文件才读、才存，别的只算：要用的都由调用的人交给它，不自己去看现在是哪个账号、背包里现在有什么。所以同一个问题在哪个页面上问都是同一个答案，测它也不用假装一个主机端。

智能体，在 `agent/`：

| 问 | 放 | 例子 |
| --- | --- | --- |
| 是一个要走路、一直按着键、吃东西，或者在后台跑的任务吗？ | `action/`。分层的任务还做不了这些，L1 以后做得了再搬 | 砍树，钓鱼，去旅行，常驻辅助（`action/assist/`） |
| 把游戏里的名字都拿掉，它还说得通吗：怎么看画面、怎么点、怎么翻清单，一次任务怎么开始、报告、结束？ | `layers/` | 重新瞄准，翻完一份清单，任务的报告 |
| 说的是物品本身、玩家的账号，或者不止一处会出现的画面，在游戏里的哪一处都一样吗？ | `shared/`，一样东西一个模块 | 名字是哪样东西，当前账号，在不在主界面，背包的面板 |
| 说的是游戏里的某一处吗：在那里看到什么、做什么、要懂什么？ | 那一处自己的包，还没有就建一个 | 灶台 `cooking/`，背包 `backpack/`，万象收藏 `album/`，手工图桌 `crafting/`，友邻的资料 `neighbors/`。最小的是 `neighbors/`，新的照着它写 |

第一问问的是做不做得到：分层的任务只经过 L1 动手，L1 还没有这四样。`action/` 里的任务照样能用 `layers/` 和 `shared/` 里现成的，只是用不了一处自己的层。

接着两问在「某一处」前面，因为随便哪种能力都说得成「是我这个功能的」：任务怎么报告、名字是哪样东西，都曾经住在最先用到它们的功能里，别的功能就用不到。都不是的，例如开关游戏，也放 `action/`。

后三处只有一个方向：一处的包用 `shared/`，`shared/` 用 `layers/`，反过来不行。`layers/` 不认识这个游戏，`shared/` 不认识哪一处。下面的要知道上面的事，就当参数收进来。

功能的包里面：

| 问 | 放 | 例子 |
| --- | --- | --- |
| 是资料、记录，或者只说一张图上有什么，给它一张图就能答，不用知道游戏现在怎样吗？ | 层的旁边 | `cooking/catalog.py`、`cooking/record.py`、`cooking/vision/`、`backpack/names.py` |
| 要看着游戏现在的画面才能答，或者对着它做一个动作吗？ | `l2/` | 现在开着哪一页，点一张卡片 |
| 是连着几步的操作吗？ | `l3/` | 给一格换食材 |
| 是决定做什么、什么时候停、报告和记下什么吗？ | `l4/` | 扫描背包这个任务 |
| 只是注册任务、把它们装起来吗？ | `wiring/` | |

第一次看到这几层的人，从下往上想：L1 是眼和手，截一张图、认一行字、点一下、等一会儿，不知道游戏演到哪了；L2 认得一个画面，说上面有什么，对着它做一个动作；L3 把几步连成一件事，例如翻完一份清单、给一道菜放好食材；L4 是玩家开始的一次任务，决定做什么、什么时候停、记下和报告什么。每层只用自己和下一层，所以测一层只要假装它的下一层。小功能也写全这四层，哪一层只有几行都行：谁能用谁，不看包里还有没有别的文件，以后加第二个任务，第一个不用动。只有这一次任务自己的事，停没停、等待、时间、日志、是谁的游戏，对哪一层都一样：L1 把它们放在一个 `task` 里原样交上来（`layers/task.py`），在 L4 里就写 `macros.task.log()`，不用一层层写转手的方法。`wiring` 在最外面，登记任务，把四层装起来。

`cooking/vision/` 和 `cooking/stove/l2/` 都认烹饪界面。`cooking/vision/` 只看交给它的一张图，说上面有什么，所以拿截图就能测，常驻辅助和旧任务也用得上；`cooking/stove/l2/` 经过 L1 看现在的画面，知道这张图还算不算数，对着它点，只给料理的 L3 用。小功能不必分成两个文件，认图的几行和用它的动作写在同一个 `l2` 模块里就行；`l2` 里的模块一个都不经过 L1 的，才放错了。

两边切法不同，因为问题不同。智能体先按游戏里的地方分包，一处就是一个功能，包里再分层：那里的画面、步骤和任务只有它自己用，改它、删它都在一个文件夹里。客户端先分层，再按页面分：几个页面显示的是同一批东西，问的是同一份记录，答案只能有一份，所以资料、记录和东西的显示放在页面下面，只有页面自己的部分按页面分。

替玩家记下来的一样东西，留在这台设备上，还是由主机端替每个账号存？它添在哪样东西上，就和那样东西存在一处：做菜方案留在本机，给方案加的也留在本机；友邻的记录在主机端，关于友邻的也存在那里。全新的东西留在这台设备上，除非每个账号要各有一份，或者别的设备也要看到同一份。

主机端替每个账号存的东西，在 `client/src-tauri/crates/obsyc-account/src/`，一份记录一个模块。几种语言都要读的资料放 `resource/data/`，都要照着的用例放 `tests/fixtures/`。

放错了，`client/tests/layers.test.ts` 和 `tests/test_layers.py` 会说错在哪、该怎么办，但它们只看得出几种。直接放在 `components/`、`hooks/`、`services/`、`stores/`、`utils/`、`agent/` 和 `agent/action/` 里的文件：名字说了是料理、背包、友邻这些的（在客户端，还要和这几层的文件有来往，只是名字像的不算，例如本地相册也叫 album；`agent/action/` 里要走路、按住键、吃东西或者在后台跑的任务不算）；只有上面这些文件夹和包在用的（在客户端，不认识它们的小工具不算，上网的服务也不算）。`catalog/` 里：参数叫 `owned`、`stock` 这些，说的是玩家自己的东西的。功能包的 `l2/` 里：一次也不经过 L1 的模块。放进 `layers/` 的，要在测试的 `FRAMEWORK` 里写上名字。别的要评审人看，例如页面里自己算了要看玩家的记录才答得了的东西。

在客户端的那几层和智能体的那些包里写错了，测试不过：用反了方向，存东西绕过了它的归属，没有页面打得开。在客户端，名字和只是看着像又判断了一遍的词，在哪里都只提醒。客户端别的文件夹里，拦的只有方向：小工具去看 store，store 用服务，服务用组件。拿两周里的 435 次提交试过，会拦下 29 次，没有一次拦错。在那里看到的别的都只提醒，不拦，和 `DESIGN.md` 的「架构检查」一样。提醒写在测试的输出里；在 GitHub 上，还写在 PR 的「Files changed」里那个文件旁边，和那次运行的摘要里。标题都是「Layers (advisory)」。觉得它说得不对，文件不用动，在 PR 里说一句就行。要不要改成拦，等这些页面和任务的旧文件都搬完了，由维护者定。

会拦人的每一条规则，测试里都有两个例子：一个正当的、只是写法不同的，放行；一个真会出错的，拦下。写不全这两个的，只能提醒。

智能体的包里，拦的也只有看得准、真会出事的：方向、类型、用例、存储、锁和停止。`tests/test_layers.py` 的 `PAIRS` 给每条留了两份：一份真会出错的写法，写着玩家或者下一个人会丢什么，它拦；一份换个样子、一样对的写法，它放行。写不出这两份的规则只提醒，例如文件叫什么名字，放进 `layers/` 的是不是每个功能都用得上，像是又判断了一遍的词。加一条规则也从这两份写起。

新的功能包不用在任何测试里登记：里面有 `wiring/` 的就是，智能体的这些测试自己找得到它，照同样的规则查。

只能从上往下用，管的是上面表里的文件夹和包。在客户端，从上往下是 `features/`、`components/options/`、`components/items/`、`flows/`、`runs/`、`tasks/`、`records/`、`catalog/`。每个任务都要经过 `runs/`，所以它不认识任何一份玩家记录：`records/` 里它只能用 `records/reading`、`records/account` 和 `records/device`，要用到某一份的，由跑这个任务的 `flows/` 交进来。不然下一个任务也把自己的记录带进来，改一处就得懂全部。任务结束后显示谁的，每个任务都一样，由 `runs/` 告诉 `records/account`；开着的页面自己会重读，`flows/` 不用管是哪个账号、哪几份记录。`stores/` 和 `services/` 不在这几层里，它们是整个程序的，同样只有一个方向。最下面是给它什么就算什么的 `utils/`、`types/`、`notifications/`，和它们旁边的 `catalog/`、`records/`、`tasks/`：都不用 `stores/`、`services/`，也不用组件。`stores/` 在中间，是程序的设置和现在的状态，它可以自己问主机端，不用服务。`services/` 在 `stores/` 上面，看得到程序现在怎样，不用组件和 hook。只写出一个类型不算用。不然拿一个小工具，会把整个 store 一起带进来，再多一个引用就绕成一圈。`runs/` 和它上面的几层都能用 `services/`，`records/` 和 `catalog/` 不能：看一份记录，不会占用游戏窗口，也不会上网。和主机端说话的 `utils/hostClient.ts` 在最底下，`records/` 和 `stores/` 用的就是它。文件挪了位置，而别人还在用原来的名字，就在原处留一行 `export … from '@/…'` 转过去，没有人用了再删，现在有 `services/hostClient.ts` 和 `services/workbenchTask.ts`。智能体别的任务能用 `layers/` 和 `shared/`，不能用一处自己的层。

## 约束

- 功能包里，每层只导入本层和下一层，任何层不导入组装入口，层旁边的模块（识别、资料、记录）不导入任何层；一处的层只给它自己用。经包外面的模块绕过去也算，测试会说出最短的一条路。`main.py` 只导入组装入口。L1 适配器在功能包里只由组装入口构造，也不从 `l1` 包重导出。这些层和它们的测试不依赖将来要删的旧料理模块，经共用模块绕道也不行；那些旧模块也不用上新的东西，到时候原样删掉。这些由 `tests/test_layers.py` 检查。
- 不在功能包里的任务（例如 `agent/action/` 里的）一样能用 `layers/` 和 `shared/`：把自己的 `Runtime` 交给 `layers/l1/runtime_adapter.py` 的 `RuntimeOps`，再把它交给要用的那一样。任务自己接着用 `Runtime` 点、按都行，共用的部分手里的旧画面会自动作废，不会照旧位置再点；走路、转镜头不经过 `Runtime`，之后调用 `RuntimeOps` 的 `invalidate`。
- 组装入口一个回调只构造一个 L1 适配器，这个回调里的所有组件共用它。组装时不截图、不发输入、不写记录，由 `tests/test_layers_wiring.py` 用假的 L1 检查。
- 观察有效性由 L1 判定：每次观察带上（宿主的焦点代数，`Runtime` 发出过几次输入，适配器的失效版本）。可能改变画面的输入（包括结果不确定的，和任务自己经 `Runtime` 发出的）、失焦或恢复，以及 L1 看不到的操作（`invalidate`）都让旧观察失效；上层问 `is_current`，不比较原始数字。L2 的位置类输入（点击、滚动、拖动、移动光标）一律带上坐标所依据的那次观察（`basis`）；这次观察已经失效时 L1 不发送，返回过期结果，上层重看后按新画面重新瞄准，同一个动作最多重看两次，不拿旧坐标重发。同一位置连点（`click_repeat`）只在第一下前核对一次画面，之后按固定间隔连点，中途有一下没发出或失焦就停下并报告不确定。没带 `basis` 的，`ty check` 会报错。
- 输入指令有三种结果：未发送、已发送、不确定（`Command`）。上层按 `Command.state`（或 `sent`、`uncertain`、`not_sent`）判断，指令没有真值，写成 `if 指令` 时 `ty check` 会报错。只有「未发送」可以直接重试或换一种方式，其余都先重新观察：滚动看到画面没动再换一种方式，点击要确认上一下没生效才补。拖动这类持续输入还带上松开是否确认、期间是否失焦。
- 功能之间不互相调用，联动靠账号的记录：一个任务读到的、做掉的写进报告，由主机端存，页面从那里知道。一个任务要按背包里有几件来做，开始时当参数告诉它。
- `agent/shared/` 一样东西一个模块，有哪些写在包的说明里；直接放在里面的不导入任何层和功能包，框架外的代码也能用。不止一处会出现、又要对着它动手的画面，放它里面的 `l2/`，例如背包的面板：打开背包看到的是它，格连商店收东西时也是它。两处看着一样时先问一句：游戏改了它，两边是不是要一起改？是才合成一份；只是长得像就各留各的，写明差别。两个功能都要的东西搬到这里或者 `layers/`，不从对方那里借。
- 宏一次只做一小步并返回结果（做完、失败及原因），便于定位出错的那一步。宏把自己的前提写成数据（例如烹饪台每轮开始前的 `PREPARE_REQUIRES`：没有高品质确认框、在烹饪界面、「开始烹饪」可用、今日熟练度未满；开火前的 `START_REQUIRES` 在同一帧上核对按钮、品质、熟练度、指定槽位和受限份数，首次点击和补点共用），检查点（`l3/checkpoint.py`）按顺序取证，遇到第一个不成立的就停，用不到的证据不去取；不成立时以明确原因结束，原因对任务意味着什么由发起的流程决定。
- 停止统一以 `TaskStopped` 传播：停止不产生结果，不当作失败或列表到底，也就不会写入读了一半的结果。L4 只在重新抛出前把已经做完的部分写进日志。`MacroFailed` 只表示业务上的失败。停止顺着父类也是 `ValueError`，所以挨着截图、点击和等待去接 `ValueError` 或者 `Exception`，会连停止一起接住：先写 `except TaskStopped: raise`，或者把只会读错一个数的那几行单独放进一个 `try`。`tests/test_layers.py` 顺着调用去找会丢掉停止的地方。
- 已经点了开始、被打断后结果不明时不自动重做；认不出、料不对、结果对不上就停下并说明原因，不猜。限定份数或指定了食材时，只有读出份数且不超过本轮上限才开火，按读到的份数记账，读不出就停下。参数不合法，或者有智能体不认识的，在操作游戏之前就拒绝（`layers/l4/task_params.py`）：照样跑，做的就不是玩家选的；执行失败和结果不明都报告未完成。
- 列表读到底、槽位换好这类完成条件，要看到目标状态本身（例如列表底部空出一行），不只凭原来的东西消失。
- 工作台不操作游戏，只读写数据文件和账号记录。
- 客户端的页面、`components/options/`、`components/items/` 和 `flows/` 不自己存东西，也不自己问主机：留在这台设备上的归 `records/`，问主机的归 `records/` 和 `services/`。选项的控件自己问主机的只提醒，例如请主机忘掉一份记录的按钮。还没开放的料理店是例外，它的两个文件由 `flows/dishShop.ts` 自己读。这几个文件夹里，直接碰浏览器存储的只有 `records/device/deviceRecord.ts`。自动流、设置、统计和小游戏的页面（`features/tasks/`、`features/settings/`、`features/statistics/`、`features/mini-games/`）是后来原样搬进来的，它们自己存的、自己问的只提醒，谁改到那里就挪到该在的地方。`features/` 里的每个文件都要有页面用到它，只当类型引用也算；一个页面也不经过别处的文件用到另一个页面，会报出最短的那条路。由 `client/tests/layers.test.ts` 检查。页面不写在侧栏哪一组，通不过类型检查。
- 输入经 `Runtime` 发送，支持 16:9 和 16:10；等待都可被暂停和停止信号打断。

## 要改这件事，去哪里

一件事只在一个地方决定。新写之前先在这里找；没有，就在它说的那件事旁边写，再在同一组里加一行。没写「客户端」「主机端」的是智能体。

最后一列说的是：别处又判断一遍，或者只改了一边，谁会说。类型检查、测试和用例在自己的 PR 里就报；写「评审人」的没有东西看着，评审时拿这张表对。两个测试里的 `OWNERS` 认的是自己判断这件事的人非做不可的那一笔，例如看一眼名单或设置、问主机端的那个地址、在画面的字里找「跳过」；只是说到这个词的不算。智能体那边它只提醒，因为一个词、一张图的名字也可能有别的用处；会拦的是 `KEPT`：自己拼一条 `config` 下的路径、自己看哪个账号是当前的、自己读背包文件。换个办法判断、不做这些的，它们认不出，所以替不了评审。

### 认画面和读清单

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 参考画面上量的位置，在现在这个窗口的哪里 | `layers/l1/ops.py` 的 `Observation`：左边面板用 `panel_point`，左下角的按钮用 `hud_point`，按不压扁的整张画面量的用 `uniform_point` | 评审人。要翻页的清单由 `tests/test_layers_paged_lists.py` 在两种窗口形状下各跑一遍 |
| 要点的时候画面已经过期，怎么重新看、重新瞄准 | `layers/l2/closed_loop.py` 的 `StaleBudget`、`aim` | 类型检查：点击和拖动不写 `basis` 通不过 |
| 是不是在能走动的主界面，右上角那排按钮叫什么、在哪里 | `agent/shared/world_hud.py` 的 `shows_world`；要点其中一个的问 `world_buttons` | `tests/test_layers.py` 的 `OWNERS` 会提醒，`action/`、`daily/` 等包外面的文件夹里也提醒，钓鱼除外 |
| 手机有没有打开，里面的应用叫什么、在哪里 | `agent/shared/phone.py` 的 `shows_phone`；要点其中一个的问 `phone_apps` | `tests/test_layers.py` 的 `OWNERS` 会提醒，`action/`、`daily/` 等包外面的文件夹里也提醒，钓鱼除外 |
| 跳过标记的样子，什么时候可以点 | `agent/shared/cutscene.py` | `tests/test_layers.py` 的 `OWNERS` 会提醒 |
| 「获得物品」页 | `agent/shared/reward_page.py`：`RewardPage` 按图认，不用读字；`shows_reward` 按它写的字认，繁体和日文也认得 | `tests/test_layers.py` 的 `OWNERS` 会提醒 |
| 有没有开着对话，它在等什么：选一个回答、按键，还是只能等它走完 | `agent/shared/dialogue.py` 的 `DialogueDetector`；只想知道有没有的，问 `shows_dialogue` | 评审人 |
| 一格物品的件数和星级 | `agent/shared/item_cell.py` | 评审人 |
| 随程序带的图标 | `agent/shared/item_icons.py` | `tests/test_layers.py`：别的模块打开图片文件会报 |
| 游戏里有哪些物品，编号、品质和图标 | `agent/shared/item_lists.py` 的 `ListedItems` | `tests/test_layers.py`：别的模块打开图片文件会报 |
| 读到的名字是哪样东西 | `agent/shared/item_names.py`，编号是 `ListedItems` 的 `number`；万象收藏的名字在客户端换成编号：`records/album/albumSync.ts` 的 `resolveAlbumItemId`；菜谱和灶台上的食材：`cooking/names.py` | 评审人 |
| 没有名字的格子里是哪样东西 | `agent/shared/item_matching.py` 的 `ItemMatcher`，按图标认；点开读过名字的下次按样子认：`agent/shared/seen_cells.py` | 评审人 |
| 一份要翻页的清单长什么样、怎么翻、一次翻多远 | 按行排的填 `layers/l2/paging.py` 的 `RowList`，旁边有滚动条的再填 `part_shown`，到头时就不用多翻几下；别的填 `PagedList`；`tests/drawn_lists/` 里放一个画它的假游戏 | `tests/test_layers_paged_lists.py`：没有画它的假游戏，或者没到头却说到头了，会报 |
| 翻页，接上各屏，看全了没有 | `layers/l3/coverage.py` 的 `ListReader`：整份读下来用 `read`，每一屏上都有事要做用 `pages`；交出 `Whole` 或 `Part`。每一行有名字、自己说得出是哪一行的清单用 `Walk` 就够：两头看到没有记在它的 `Coverage` 里，由 `Coverage.of` 说是哪一种 | 类型检查：`Whole` 和 `Part` 不分开处理通不过，也都不能当成「是」或「不是」。`tests/test_layers_coverage.py`：自己翻清单、自己说看到底了会报 |
| 背包有没有打开，打开的是哪个页签 | `agent/shared/backpack_tabs.py` 的 `backpack_tab`；格连商店的出售页和友邻的赠礼页也有这个面板，它不当成背包 | 评审人 |
| 背包的面板：页签、格子、翻页、点选一样物品读它的说明 | `agent/shared/l2/backpack_panel.py` 的 `BackpackPanel`，格子在图上的位置在 `agent/shared/backpack_grid.py` | 评审人。别的任务里还有自己的三份：`action/open_meteors.py`、`agent/glenn_food.py`、`glenn_sell_vision.py` |
| 点开的说明连着几张读不到名字就停 | `layers/l3/cards.py` 的 `UnreadCards` | 评审人 |
| 认过的图片留到下次用，放在哪 | `agent/shared/kept_pictures.py` | `tests/test_layers.py`：别的模块打开图片文件会报 |

### 做菜

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 烹饪界面开着哪一页，在这一页点哪里去下一页，这一页的食材列表画在哪 | `cooking/screen/l2/cooking_page.py` 的 `CookingPages`；要到哪一页，用 `cooking/screen/l3/cooking_page.py` 的 `go_to` 说一声 | 类型检查：自己去设列表的位置。`tests/test_cooking_pages.py`：一页少写了什么。`tests/test_layers.py`：自己另造一份 `CookingPages`；自己去认那几个字的，`OWNERS` 只提醒 |
| 选中的是哪道菜，游戏怎么说它，从它往下走的按钮在哪 | `cooking/screen/l2/selected_dish.py` | 评审人 |
| 菜谱列表里有没有这道菜，游戏说它学会没有、能不能做 | `cooking/recipes/l4/listed_dishes.py` 的 `ListedDishes`。一次运行先问它，再把菜交出去，所以谁做这道菜，手里的都已经选好 | `tests/test_cooking_task.py`：游戏有一种说法，这里不认识。自己去列表里找菜的，`tests/test_layers.py` 的 `OWNERS` 只提醒 |
| 食材列表在每个界面上画在哪、最后一行停在哪，格子和滑块在哪，一格是什么食材 | `cooking/vision/ingredient_grid.py` | 评审人 |
| 一张成品图是哪道菜，「获得物品」里的也是 | `cooking/vision/dish_pictures.py` | 评审人 |
| 做菜方案能设什么，怎么交给智能体 | 客户端 `records/cookingPlan/cookingPlanSettings.ts`、`records/cookingPlan/cookingAutoCookPlan.ts`，智能体 `cooking/plans/l4/options.py`、`cooking/plans/l4/plan.py`，两边读同一份 `tests/fixtures/plan_cases.json` | 用例：有一项没写进去，或者有一边不认识，都会报 |
| 一次做菜的要求和规则 | `cooking/stove/l3/cook.py` 的 `CookOrder`、`CookRules` | 评审人 |
| 点「开始烹饪」、游戏在做之前问的话、后面的页面怎么过去，灶台和自由烹饪都用它 | `cooking/start/`：`l3/start.py` 的 `Start`，`l3/pages.py` 的两种办法。会问哪些在 `cooking/vision/questions.py` | 类型检查：有一处没说怎么答。`tests/test_layers.py`：自己去点「开始烹饪」，灶台和自由烹饪互相引用。`tests/test_cooking_start.py`：同一串画面给两边，各做什么 |
| 一道菜在哪做 | `cooking/plans/l4/places.py` 的 `place_of`，看清单里的这一项。别处都不分是哪个地方：一次运行只问 `Cooker`（`cooking/dish/l4/cooker.py`） | 类型检查：向一个地方要只有它才会的，还有没说自己有没有单独一页的地方。`tests/test_layers.py`：知道一次运行的事、或者向别的地方借东西的 |
| 要保留的食材怎么留住 | 跟着 `CookOrder.keep` 到灶台，`CookPolicy` 每次点开始前核对；接管格子、限制份数在 `cooking/stove/l4/slot_guard.py`，自由烹饪选料时在 `cooking/free/l3/free_units.py` | 类型检查：一道菜没说要保留什么。`tests/test_cooking_kept_back.py` |
| 做菜用掉的怎么扣，开了火却没看到结果的怎么算 | `cooking/dish/l4/account.py` 的 `Spending`；没看到结果的那一份由灶台和自由烹饪报给 `uncounted` | `tests/test_cooking_kept_back.py`、`tests/test_cooking_free_cook.py`：不管在哪一步中断、哪种途径做的，没报会失败 |
| 做菜时看到的说给谁听 | `cooking/stove/l4/stove.py` 的 `Stove` | 类型检查：到灶台没说谁听。`tests/test_cooking_task.py`：有一项没人听 |
| 一次做哪些菜，为了什么 | `cooking/plans/l4/auto_cook.py` 的 `asked_for` 选一种 `Plan` | `tests/test_plan_cases.py`：任务的选项有一项没在这里读 |
| 料理工作台的扫描、自动做菜和料理店同时只跑一个，每一页都说得出在跑的是哪个，点哪里的停止都停它 | 客户端 `flows/cookingRun.ts`，几个任务各一个文件，都从它开始。两种扫描只有这一点特别（`scanHere`），别的和所有扫描一样走 `runs/scanRun.ts` | 客户端 `cookingRun.test.ts` |
| 灶台一轮里怎么定：做几份、能不能点「开始烹饪」、确认框怎么答、要不要再试、算不算做成 | `cooking/stove/l3/cook_policy.py` 的 `CookPolicy`；自由烹饪一次一份，在 `cooking/free/l3/free_tray.py`、`cooking/free/l3/free_cook.py` | `tests/test_cooking_policy.py`：改了哪个决定，表里那一行会报 |
| 一道菜怎么结束、怎么说、清单接着怎么走 | `cooking/dish/l4/endings.py` | `tests/test_cooking_auto_cook.py`：停止原因没写明结果会报 |
| 一道菜在这个账号下怎样：解锁没有、熟练到哪、是记下的还是推出来的、算不算「未烹饪」 | 客户端 `records/recipeStatus/recipeStatus.ts` 的 `getRecipeStatus`、`uncookedReason`，记了什么归 `records/cooking`；智能体 `cooking/dish/l4/account.py` 的 `learned`、`proficiency` | 客户端 `layers.test.ts` 的 `OWNERS`。用例 `tests/fixtures/records/cooking.json`：只改一边会报 |
| 自动流里「自动做菜」的菜谱清单和单独保留两个选项：写得对不对，在任务列表里怎么说 | 客户端 `records/cookingOption/cookingOption.ts`，只看形状，不认识菜谱。里面每一项是什么意思，归 `records/cookingPlan` | 客户端 `cookingPlanOption.test.ts`。主界面一打开就去问带着一串别的模块的，`layers.test.ts` 会提醒 |
| 自动做菜和自动探索的清单收哪些菜，一道菜算不算还没学会 | 客户端 `records/cookingPlan/autoCookDishes.ts` | 评审人 |
| 自动做菜按现在的设置会不会做一道菜，做得了几份 | 客户端 `records/cookingPlan/autoCookServings.ts` | 客户端 `layers.test.ts` 的 `OWNERS` |
| 往制作队列、自动做菜的清单里加东西 | 客户端两个 store 的 `atLeast`：`records/craftQueue/craftQueueStore.ts`、`records/cookingPlan/cookingAutoCookPlanStore.ts`。只说至少要多少，不到才补，够了不动 | 客户端 `craftQueue.test.ts`、`cookingAutoCookPlan.test.ts`。先看了有几件再自己加，评审人才看得出 |
| 从愿望单或预设导入制作队列 | `features/furniture-clothing/CraftImport.tsx` 只保留弹窗草稿。`flows/craftImport.ts` 核对账号并衔接背包、愿望单与队列。`records/craftQueue/` 检查容量并在写入前核对队列 | 客户端 `wishlist.test.ts`、`craftQueue.test.ts`，两处入口都要先预览，确认只改队列 |
| 家具和服饰的来源、清单和成品库存 | 客户端 `catalog/livingCatalog.ts` 定来源分组，`records/wishlist/` 按玩家选择算购买费用。`records/living/` 筛选可添加的物品，`livingShortfall` 问库存的 `heldCount` 和 `certainCount`，愿望单提示和导入抵扣都照它算 | 客户端 `wishlist.test.ts`、`craftQueue.test.ts`。件数不确定不抵扣 |
| 制作预设 | 客户端 `records/craftQueue/craftPresetStore.ts` 存本机预设，按名字核对再更新或删除。本次制作只减队列 | 客户端 `savedFiles.test.ts`、`twoPages.test.ts`、`craftQueue.test.ts` |
| 这种食材能不能用、能用几个、为什么不能再多 | 理由都在 `cooking/plans/l4/limits.py`，食材品质范围也在那里，跟着 `CookOrder.max_rank` 到灶台。别处只问它的回答，也就是 `cooking/stock/allowance.py` 的 `Allowance`。客户端是 `records/cookingPlan/cookingPlanStock.ts` 的 `pickLevels`，两边读同一份 `tests/fixtures/stock_cases.json`；页面问同一个文件的 `usableCount`、`sureShortages`，没看清时它们说不知道 | 用例：只改一种语言会报。类型检查：去看理由的，一道菜没说能用多好的食材，还有没人告诉它能用多少的槽位和托盘。`tests/test_cooking_one_bag.py`：有一处没算数的理由 |
| 一次运行做到一半，知道还剩多少 | `cooking/stock/ledger.py` 的 `Ledger`：列表上看到的扣掉之后用掉的，没看过的按记录。看到、用掉、说不准都告诉它。那是谁的记录、什么时候写，归 `cooking/dish/l4/account.py` 的 `Account` | 类型检查：不告诉它，自己去改账。`tests/test_cooking_one_bag.py`：一道菜用掉的，下一道还当它在 |
| 每轮以后游戏自己往格子里补什么，放好的格子能不能不动 | `cooking/stock/refill.py`。灶台、槽位和账本都问它 | `tests/test_cooking_refill.py` |

### 常驻辅助

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 玩家在玩的时候，怎么看游戏、怎么在里面动手 | `action/assist/hands.py` 的 `Hands`，不经过 L1：任务独占游戏，不在前台就等着；常驻辅助是客人，不等，不抢焦点，窗口在后面也照样看 | `tests/test_assist_kinds.py`：有一样照任务的办法去看、去点。那样循环要等到游戏回前台，别的也跟着等 |
| 什么时候截一张画面，给谁看、谁先看，停下来时做什么 | `action/assist/loop.py`，和 `action/assist/kinds/__init__.py` 的 `KINDS`，那里还写着各样多久看一次。先后有讲究的，那一行写着为什么 | `tests/test_assist_stories.py`，看的是玩家看得到的 |
| 有一样忙了一阵以后，什么不算数了 | 它自己说，用 `action/assist/help.py` 里的话：`Look.TOOK_OVER`，白忙一场是 `Look.IN_VAIN`，排在它后面的就不看那张几秒前的画面。别人的轮次、正在说的对话也不算数了，`leaves` 写 `Gap.BUSY` 或者 `Gap.ANEW`。循环和记着东西的都照这个办，不问是谁 | `tests/test_assist_kinds.py`：忙了一阵不说。`Gap` 里添了只合一样用的词，看评审人 |
| 是不是开着对话、谁都不许往里按键，现在能不能用工具 | `action/assist/facts.py` 的 `Talk` 和 `Strength`。一样帮忙要告诉别的帮忙的只有这两件 | `tests/test_assist_kinds.py`：还没人答就先问，或者一样用了另一样。没有添第三件，看评审人 |

### 有多少

「有几个」是三个问题，库存只答第一个：

- 真有几个，有多确定：库存。它不管谁要留多少。
- 给了数量和限制，还剩几个能用，够做几份、几件：纯计算。做菜的在客户端 `records/cookingPlan/cookingPlanStock.ts` 和智能体 `cooking/plans/l4/limits.py`、`cooking/stock/shares.py`，家具的在客户端 `records/crafts/craftsFromStock.ts`。
- 要留几个，先给哪道菜：做菜方案，在客户端 `records/cookingPlan/`。

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 一种食材有多少、有多确定：看过、手动填过、用掉、可能用掉以后各变成什么样 | 看过和手动填过只在主机端说：`backpack/ingredients.rs`，灶台的列表和背包是同一条规则。边做边扣、选料时读到的一档归智能体 `agent/shared/inventory.py`。由记下的推出「有几件、多确定」两边都会，读同一份 `tests/fixtures/cooking/inventory_events.json`；背包里的其他物品是主机端 `backpack/tab.rs`。能拿去种的花另有一本账，见「花朵和农作物」 | 用例：只改一种语言会报。智能体别的模块自己翻记录里的库存，`tests/test_layers.py` 会提醒 |
| 一样东西在背包的两个页签里都有，哪个数算数 | 主机端 `backpack/number.rs` 的 `which_tab_counts`，食材和别的都问它，页面看到的、送礼要扣的也都照它：读到了数的先于没读清的，都读到的看哪个晚，同一次扫描里看能看全这一类的那个页签 | 类型检查：`backpack/tab.rs` 以外看不到单独一个页签的数。用例 `tests/fixtures/cooking/inventory_answers.json`：主机端和页面照着同一份答 |
| 一样东西是食材还是别的，各存在背包的哪一处；从里面拿几样，再放回去 | 主机端 `backpack/inventory.rs`，要读要改都找 `backpack.rs`：送礼用它的 `Exchange` 拿，从哪个账号的背包拿的写在收条（`Receipt`）上，友邻记录只替它留着，撤销时交回去，放回原来那个背包。从哪个数里拿了几件，记在那个数自己身上（`backpack/number.rs` 的 `Number::given`，写成什么样在 `backpack/given.rs`）：重新读到或手动填的是一个新的数，身上没有这一笔，所以不用比时间，那以后又数过的就不加回去。没看清有几件的也照样拿，数量仍然是不知道，只记着拿走过（`Number::used`），页面就不再说至少有一件。库存只有这一份：料理记录里没有，要两份的各问各的 | 类型检查：`backpack/` 里的几个模块，和收条上写着什么，`backpack.rs` 以外看不到。`tests/test_host_modules.py`：主机端别的模块去开背包的文件会报。客户端 `layers.test.ts`：给背包再开一个 store 会报 |
| 一个任务要按背包里有几件来做 | 开始时当参数告诉它：由开始它的页面或者主机端去问知道的那一处，页面问的是 `records/inventory/inventory.ts`。读到的、用掉的写进任务的报告，由主机端存。智能体里只有做菜自己读、自己写，而且只有食材，因为它边做边扣，在 `cooking/record.py` | `tests/test_layers.py`：智能体别的模块自己读背包文件会报 |
| 背包有哪几个页签，哪里能看全哪几类东西 | `resource/data/item_places.json`，三种语言都读它：灶台的列表在最前，后面从上到下是背包的页签；空着的，是那里的东西我们的名单里没有全。一个页签在游戏里叫什么、图标在哪、上面的东西怎么显示，在智能体 `agent/shared/backpack_tabs.py` | 读的是同一份。智能体少写了一个页签：用例 `tests/fixtures/tasks/backpack_scan.json`；页面少了它的名字：类型检查 |
| 哪几件家具和服饰，背包的哪个页签看得全 | 客户端 `catalog/backpackTabs.ts` 的 `homeTab`，读 `scripts/sync_living_catalog.py` 从两份资料写出来的 `livingTabs.json`。发型、眼睛这些图鉴里算服饰，哪个页签都不列 | `tests/test_living_catalog.py`：资料更新了没有重写会报，多了一类没说在不在背包里也会报 |
| 一整类食材有哪些、叫什么 | `resource/data/ingredient_kinds.json`，智能体和客户端都读它 | 两边读的是同一份，没有第二份可错。另写一份，评审人才看得出 |
| 页面上问一样东西有几件，是确定的还是可能有，是不是肯定没有 | 客户端 `records/inventory/inventory.ts` 的 `heldCount`，只问主机端算好的，不自己判断；说得准时是几件用 `certainCount`。家具、礼物和灶台问的是同一份库存，改也只有 `setMaterialCount` 一处；灶台从 `useIngredientStock` 拿，从没记过食材时是 null。它该在的页签整页看过、没有它，才是没有；主机端说什么、客户端怎么答，两边读同一份 `tests/fixtures/cooking/inventory_answers.json` | 类型检查：页面拿到的库存里没有原始数字。用例：只改一边会报。`layers.test.ts` 的 `OWNERS` 提示：自己比了确定的和可能的 |
| 食材够不够做一份菜，够做哪些菜 | 客户端 `records/recipeStatus/recipeStatus.ts` 的 `ingredientsFor`，`records/recipeStatus/dishesFromStock.ts` | 评审人 |
| 材料够做几件家具，还差什么 | 客户端 `records/crafts/craftsFromStock.ts` 的 `checkCrafts`，制作队列、礼物推荐都问它，愿望单要写也问它。前面的说不准做得了几件时，后面的也按最少、最多说。灶台有一叠没认出来时，和做菜一样答说不准，不说不够（`heldFor`） | 客户端 `craftsFromStock.test.ts`：不管没数清的到底有几个，真做得了几件都在它说的范围里。另算一遍，`layers.test.ts` 的 `OWNERS` 会提醒 |
| 做完家具，用掉的材料和多出来的成品怎么记进背包（还没有做） | 加的时候走这一条：智能体的报告写明每种做成几件；主机端在 `scan_reports.rs` 给 `CraftQueue` 一个收下它的函数；存在 `backpack.rs`，材料减掉和成品加上写在同一次，用报告的编号认出收过的。不能只减材料：礼物推荐里「自己做」的，现在是标「已送」时才扣材料（`records/giftPlan/giftPlan.ts` 的 `takenBy`），那样会扣两遍。成品记进了背包，推荐就从背包里拿，送出去只扣成品，撤销也只还成品 | 评审人 |
| 今天在别人的格连商店里还能买几件 | 客户端 `records/purchases/purchasesStore.ts`：愿望单里买的和买来送友邻的一起算，愿望单和礼物推荐都问它；友邻记录还没读到时不知道，是 null | 客户端 `wishShops.test.ts`、`giftPlanPanel.test.ts`。另算一遍，评审人才看得出 |

### 图鉴和收集

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 图鉴的收集标记：谁能加、谁能取消、凭什么，从什么时候起标着，没标的算不算没收集 | 每个账号一份：主机端 `marks.rs`，客户端 `records/marks/handbookMarksStore.ts`，页面上用 `records/marks/useHandbookMarks.ts`；智能体只读，在 `agent/shared/marks.py`。改的人只说标哪些、去掉哪些，是玩家点的还是任务看到的，和哪几份清单游戏里整个列出来了；别处刚标的都留着。每个名字都认准了才算整个列出来：有一个没认出来，它正是收集了、却没标上的那一种，原来说是全的也收回（`records/album/albumSync.ts` 的 `planOfSync`）。一本图鉴有哪些东西、在记录里叫什么，写在它的资料旁边，例如 `catalog/handbookCreatures.ts` 的 `creatureHandbook` | 用例 `tests/fixtures/records/marks.json`：只改一边会报。客户端 `handbookMarks.test.ts`。标记还不分账号时，浏览器里存着几份清单，由 `records/marks/oldMarksStore.ts` 交给账号：只有一个账号时直接交给它，有几个时等玩家在图鉴页上选（`components/items/oldMarksNotice.tsx`）。一个账号的每本图鉴只收一次，收没收过、有哪些是玩家取消过不能带回来的，由主机端随标记存着（`marks.rs` 的 `old_lists`）。清单以后不再更新：别处去读，`layers.test.ts` 的 `OWNERS` 会报 |
| 背包里有的，图鉴里什么时候标成已收集 | 主机端收下一次扫描时一起标，标给扫描时登录的账号，不用开着页面：`backpack.rs` 的 `keep_scan` 叫 `marks.rs` 的 `see`，哪本图鉴有它在 `handbook_of` | 用例 `tests/fixtures/tasks/backpack_scan.json`，`marks.rs` 里的测试 |
| 玩家有没有一样东西 | 先分清问的是哪样。收集过没有：看标记就够，扫描背包看到的（作物和花还没有）、自动制作做出来的、万象收藏里有的，看到时就标给那个账号，不用再和背包合起来判断；家具和服饰的「有没有」问的是这个。背包里现在有几件：问 `records/inventory/inventory.ts` 的 `heldCount`；手头有几株花能种，问的是 `records/flowerInventory`。肯定没有：要有一份没标就是没收集的清单才说得了（`readMarks` 的 `whole`），不在背包里不算，身上穿的就不在背包里 | 评审人 |
| 一道菜收没收集，这个账号知不知道 | 客户端 `records/cooking/collectedRecipes.ts` 的 `wholeRecipeMarks`，智能体 `cooking/dish/l4/account.py` 的 `collected`。菜的标记在料理记录里，和做菜的任务学会的写在一起；别的图鉴的都在标记的记录里 | 客户端 `layers.test.ts` 的 `OWNERS`。用例 `tests/fixtures/records/cooking.json`：只改一边会报 |
| 哪些食材这个账号肯定没收集，扫描库存可以照着排除 | 智能体 `cooking/collected.py` 的 `not_collected`：扫描认出是谁的游戏以后才问，读那个账号的标记（`agent/shared/marks.py`），只排除说得准「没标就是没收集」的那几类。还没有标记的账号，照以前版本写在料理记录里的那份 | `tests/test_cooking_collected.py`，读的是用例 `tests/fixtures/records/marks.json`：主机端换了写法会报。客户端 `handbookIds.test.ts`：图鉴里的一样东西对不上是哪种材料 |
| 同步万象收藏读到的，凭有多确定是谁的图鉴能做什么：直接存给谁，先问的话问哪个账号，能不能问取消标记，整页读全了算不算全 | 有多确定由智能体说：`album/l4/album_scan.py`。能做什么：客户端 `records/album/albumRights.ts` 的 `albumRights`，流程照着存、照着问，玩家说了才存 | 客户端 `albumRights.test.ts`。流程和页面自己看 `account_certain`，`layers.test.ts` 的 `OWNERS` 会报 |
| 同步万象收藏以后，问不问要不要取消一个收集标记 | 哪些标记能问：客户端 `records/album/albumMarksStore.ts`。什么时候问：`flows/album.ts`，扫描完时页面还开着就问，已经关了就等玩家点「重放上次结果」，不自己弹出来 | 客户端 `albumRemoval.test.ts`。报告里的字段有用例 `tests/fixtures/tasks/album_scan.json` |
| 同步读到的怎么存进一个账号的标记和料理记录 | 客户端 `flows/albumMarks.ts`：菜先存，几本图鉴的再一次存完。有一份没存下，重放一次只补还没存的 | 客户端 `albumProgress.test.ts` |
| 友邻喜不喜欢一样东西：喜欢、不喜欢、两边都对得上、不知道 | 客户端 `catalog/giftReactions.ts` 的 `opinionOf`。推不推荐送是另一件事：`records/giftPlan/giftPlan.ts` | 客户端 `layers.test.ts` 的 `OWNERS`。礼物推荐（`records/giftPlan/giftSupply.ts`）自己翻名单，还没问这里：花的答案和花朵页不一样，等作者定 |
| 哪些友邻已经结识，喜好解锁了哪些，今天还要给谁送 | 客户端 `records/neighbors/neighborProgress.ts` 的 `metNeighbors`、`foundState`、`giftDay` | 客户端 `neighborProgress.test.ts`、`neighborRecord.test.ts`。另判断一遍，评审人才看得出 |
| 今天给谁送什么，每样要几件，背包里拿得出几件 | 客户端 `records/giftPlan/giftPlan.ts` 的 `planGifts`、`giftPieces`、`spareCount`。要加进制作队列时，交给 `atLeast` 的是 `giftPieces`，不减已经排的。手头有什么能送，在 `records/giftPlan/giftSupply.ts` 里凑齐 | 客户端 `giftPlan.test.ts`、`giftSupply.test.ts`。另判断一遍，评审人才看得出 |
| 礼物会不会解锁打开的喜好标签 | 客户端 `records/giftPlan/giftPlan.ts` 的 `giftUnlockHints` 复用 `opinionsOf` 和 `possibleLikes`。解锁状态不改变提示，反感先于喜爱。`catalog/handbookGiftTags.ts` 的 `observedGiftCredit` 按友邻、物品和标签查实测记录，只用于多重匹配的提示与清单一级排序，不参与自动推荐。`catalog/handbookGiftItems.ts` 的 `giftPrice` 给清单和推荐提供单价。`records/giftPlan/giftSupply.ts` 的 `orderPreferenceItems` 按解锁可能性、背包成品、单件售价排序，成品问 `heldCount` | 客户端 `giftPlan.test.ts`、`giftSupply.test.ts`、`giftTagBackpack.test.ts` |
| 送出一件礼物要记下什么，撤销时怎么改回去 | 客户端 `flows/giftGiven.ts` 说送了什么、用掉什么。主机端 `neighbors.rs` 一次记下它、从背包减掉、把发现的喜好记成已解锁，撤销时也一起改回去；同一笔再记一次还是一笔。背包重新读到以前，页面推荐时先去掉刚用掉的几样：`records/giftPlan/giftPlanStore.ts` 的 `spentFrom` | 用例 `tests/fixtures/records/neighbors.json`：只改一边会报。客户端 `giftPlanPanel.test.ts` |

### 花朵和农作物

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 一株花和邻株怎么判定，一块花田能开出什么、开几朵 | 客户端 `catalog/flowerGarden.ts` 的 `evaluateGarden`、`estimateYieldDistribution`。找阵型时每秒要评很多次，走的是 `catalog/flowerLayout/flowerEmpiricalEval.ts`：判定几次得和它一样，开几朵是近似 | 客户端 `flowerFastScore.test.ts`：判定次数不一样会报。`flowerBreedingModel.test.ts`：开几朵和模拟的差到 5% 会报 |
| 按哪个杂交模型算，实测的概率是多少；每种品质一天最多开几朵 | 客户端 `catalog/flowerYield.ts` 的 `BreedingModel`、`MODEL_DEFAULT_BASE_RATE_PCT`、`EMPIRICAL_NEW_COLOR_SHARE`，和 `catalog/flowerGarden.ts` 的 `COMMUNITY_DAILY_CAPS`。社区有了新的实测，改这几个数，再看找阵型时的近似系数 `M3_CROWDING`（`catalog/flowerLayout/flowerEmpiricalEval.ts`）还准不准 | 客户端 `flowerBreedingModel.test.ts` |
| 选中的配方怎么种最好，两种摆法哪个更好，找多久 | 客户端 `catalog/flowerLayout/`，整个是一个模块，只有 `catalog/flowerLayout/index.ts` 一个口子。哪个更好是 `flowerEmpiricalEval.ts` 的 `isBetterScore`，每个求解器都问它 | 客户端 `layers.test.ts`：绕过口子的不过。改了求解器自己跑 `client/benchmarks/flowerQuality.mjs`，它和原版逐个比 |
| 几条配方能不能种在一块，几株够不够杂交一次 | 客户端 `catalog/flowerHybrid.ts` 的 `canToggleMultiRecipe`、`hasParents` | 评审人 |
| 手头有几株花，留着几株，拿得出来种的还有几株 | 客户端 `records/flowerInventory/flowerInventory.ts`。排阵和杂交都照 `availableFlowers` 算：留着的不算，格连商店有卖的要多少有多少。怎么改在 `flowerInventoryStore.ts`，留在这台设备上，几个账号共用。背包里也有花，那是另一本账，两边的数不相加 | 客户端 `flowerInventory.test.ts`。另算一遍，评审人才看得出 |
| 手头的花现在配得出什么，一条配方还差几株，接下来能得到哪些新花 | 客户端 `records/flowerBreeding/flowerBreeding.ts` | 客户端 `flowerBreeding.test.ts` |
| 排阵计算器上选了什么：哪些存着，哪些只在这一次用，别的窗口改了以后哪些还算数 | 客户端 `records/flowerPlan/flowerPlan.ts`：存的是 `FlowerSettings`；试着改的株数、浇水和手绘的花位（`FlowerTrial`）由页面拿着，`trialOn` 说它们还算不算数。连在一起才说得通的几项，改了一项就一起存（`changedSettings`） | 客户端 `flowerPlan.test.ts`；`twoPages.test.ts`：两个页面各改一处，有一处没了会报 |
| 每种亲本拿几株、哪几条配方去问求解器 | 客户端 `records/flowerPlan/layoutInputs.ts` | 客户端 `flowerPlan.test.ts` |
| 花田实测记下什么，加起来说明什么 | 客户端 `records/flowerJournal/flowerJournal.ts` | 客户端 `flowerJournal.test.ts` |
| 放进肥料桶的材料合成什么、几袋、要多久，想要一种肥料该放什么 | 客户端 `catalog/fertilizer.ts` | 客户端 `fertilizer.test.ts` |
| 正在发酵的那桶肥什么时候好 | 主机端 `obsyc-app/src/fertilizer.rs` 记着，到点发提醒；客户端 `records/fertilizerTimer/fertilizerTimerStore.ts` 只看和清掉，几点按主机端的钟算 | 客户端 `fertilizerTimer.test.ts` |
| 一种作物在菜市怎么卖最划算 | 客户端 `catalog/cropMarket.ts` | 客户端 `cropMarket.test.ts` |
| 种出一种果实的机会有多大，焕彩的又有多大 | 客户端 `catalog/cropPlannerRates.ts`、`catalog/cropRadiant.ts` | 客户端 `cropPlan.test.ts`、`cropRadiant.test.ts` |
| 手头的种子和移栽株够凑几套果王的阵料，一次种植规划拿什么去算 | 客户端 `records/cropPlan/cropPlan.ts`。库存和保底都由页面交给它，它不自己去看背包 | 客户端 `cropPlan.test.ts` |
| 种植等级和果王保底 | 客户端 `records/cropNotes/cropNotesStore.ts`，玩家自己记的，留在这台设备上 | 客户端 `cropNotes.test.ts` |
| 花朵株数和收集标记 | 客户端 `flows/flowerCounted.ts` 只记录手填或扫描得到的株数。点图标时由 `features/flowers/useFlowerMarks.ts` 切换收集标记 | 客户端 `flowerPlacementPanel.test.ts` |

### 账号和记录

说「这个账号」之前先分清是哪一种，凭它能改的不一样：

| 是谁 | 问哪里 | 凭它能改什么 |
| --- | --- | --- |
| 页面上看的 | 客户端 `records/account/shownAccount.ts` | 玩家自己点的、填的 |
| 这次在游戏里读到 UID 的 | 智能体 `RunAccount` 的 `now.shown`，报告里的 `account_certain`，主机端 `Found` 的 `certain` | 这次读到的、用掉的。万象收藏里是客户端当前的账号，读到一次就够（`as_expected`），是别的账号时还得在第二个页面上再读到一次（`confirmed`）；没到这一步就算没认准 |
| 猜的：这次没读到 UID，先当成客户端当前的账号 | 智能体 `RunAccount` 的 `now.key`，主机端 `certain_key` | 只知道一个账号时，扫描读到的、做菜用掉的照样写，因为没有别人。知道几个时都不写，写错了就留在别人的记录里（主机端 `Found::may_go_in`，智能体 `RunAccount` 的 `may_go_in`）；做菜照客户端打开的那个账号的库存接着做，用掉的等读到 UID 再写。万象收藏开着页面，知道几个都先问玩家要不要存给这个账号，存了也只补充，不取消 |

以后加会减少、取消或者换掉玩家东西的，照最后一行里扫描的做法。

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 任务读的是谁的游戏，读不出 UID 时算哪个账号 | `agent/shared/current_account.py`。读不出时怎么办，每个任务在认账号的那一行自己选一种（`RunAccount` 的 `unread`，扫描是 `settle_account` 的）：`refuse` 说不准就不开始，背包和友邻选它；`nobody` 说不准也接着做，算谁都不是，万象收藏和自动制作选它；`opened` 算客户端料理工作台打开的那个账号，料理选它。主机端是 `obsyc-account` 的 `account_files.rs`，两边读同一份 `tests/fixtures/account_choice.json` | 类型检查：没说读不出时怎么办的不通过。用例：只改一种语言会报。智能体别的模块自己判断，`tests/test_layers.py` 的 `KEPT` 会报 |
| 一次任务从头到尾说的是同一个账号 | `agent/shared/current_account.py` 的 `RunAccount`：开始时认一次，从这个账号的记录里知道的、要写进去的都跟着它。后来认出是别的账号：自动做菜还没动手就按这个账号从头来，动过手就在下一道菜之前停下（`cooking/plans/l4/plan_run.py`）；自动制作停在下一件之前（`crafting/l4/craft_queue.py`）；扫描在存之前再看一眼，前后是两个账号就不存（`KeptReport`）；万象收藏每读完一页看一眼，直到认准（`AccountReport.look_again`），一直没认准就先问玩家 | `tests/test_run_account.py`。功能包里自己去问 `account_key()`，`tests/test_layers.py` 会报 |
| 任务还在跑，它写的记录开着的页面什么时候看到 | 智能体 `agent/shared/account_files.py` 的 `LockedFiles`：放开锁就说一声，主机端 `obsyc-obsyc` 的 `consume_records_written` 转给页面。写记录的人不用管 | `tests/test_cooking_record.py`，主机端 `obsyc-obsyc/src/events.rs` 的测试 |
| 做菜用掉的、选料时读到的、学会的，写进谁的记录，什么时候写 | 智能体 `cooking/dish/l4/account.py` 里 `Account` 的 `_write`，全都从那里过：说得准是谁的就边做边写；说不准、或者记录正忙时先等着；读到 UID 时一次写进那个账号，一直没读到就哪个都不写，运行结束时告诉玩家（任务用 `with` 打开它的 `Account`）。等着的那些在 `cooking/owed.py` 的 `Owed`，还剩几个照样算进去 | `tests/test_run_account.py`、`tests/test_cooking_record.py`。智能体别的模块自己去写，`tests/test_layers.py` 的 `KEPT` 会报 |
| 一个账号的记录在哪个文件，没有账号时记的在哪、归谁；写它要拿哪把锁 | `agent/shared/account_files.py`，主机端 `account_files.rs`：每种记录在那里占一行，哪里和别的不一样就写在那一行里。给一个账号存东西从哪一份改起，是它自己的，还是它会接手的、没有账号时记的那份，也只由主机端说，在打开时判断一次（`open`），先问的和真去改的照同一句。只是去看什么都不挪：到要存的那一刻，或者页面已经读出来要显示时，才照打开时的答案归这个账号（`take_over`），中间换了人玩也不再判断，所以被拒绝的改动和扫描不动任何文件。用没有账号时的名字来的改动，只有知道的账号仅此一个时才归它（`changed_key`），分不清的留在默认记录里。没有锁就没法写，拿的不是这种记录的锁也写不进。读不出来、存不下、拿不到锁时，原因里只说是哪种记录、怎么了，不带路径和 UID（主机端 `file`，智能体 `file_io.py` 的 `RecordError`）：它会到网页、日志和任务日志里。钓鱼和收获的统计还用自己的 `ledger_path`，文件名是一样的 | 类型检查，和两种语言各一个测试；`tests/test_layers.py` 的 `KEPT`：这些包里别的模块自己拼 `config` 下的路径会报；`tests/test_host_modules.py`：主机端的一个模块去开另一种记录的文件会报；`obsyc-account/tests/account_records.rs`：先问到的和改的时候找到的不是同一份，被拒绝的改动挪了文件，或者报错里有路径、UID，会报；`tests/test_account_file_errors.py`：智能体里谁绕过 `file_io.py` 去读、写、锁这些文件，或者报错里有路径、UID，会报 |
| 这个账号是不是客户端现在的，主机端有没有它 | 客户端 `records/account/accountRecord.ts` 的 `isActive` 和 `isKnown` | 客户端 `layers.test.ts` 的 `OWNERS` |
| 页面上显示的是谁的，现在玩的是谁 | 客户端 `records/account/shownAccount.ts`，所有页面只有这一个答案：每种记录的 store 都照它去要，换了人就先放下手里那份。在哪个页面挑了账号（`showAccount`，页头的选择用 `useAccountChoice`），所有页面都换过去，谁登录游戏都不再变；没挑过时跟着游戏走。页面开始的任务结束后，存进了谁的记录就显示谁的（`taskEnded`，只有 `runs/` 说）：是现在玩的那个，就重新跟着游戏走；没给谁存下东西，就不动。游戏里是谁由主机端 `account_files.rs` 的 `account_in_use` 说，问哪种记录都一样 | 客户端 `shownAccount.test.ts`：不管答复谁先谁后，两个账号的东西不会并排。`layers.test.ts`：给每个账号各开一个 store，页面自己去读某个账号的，或者流程自己说任务结束后显示谁，会报。`scanRun.test.ts`：扫描怎样结束，显示谁。主机端 `obsyc-account/tests/account_records.rs`：每种记录打开的是同一个账号 |
| 主机端存的记录：怎么读、怎么存、先后怎么排 | 主机端 `obsyc-account/src/account_records.rs` 的 `records!`，客户端 `records/account/accountRecord.ts`，读和改的先后在 `records/account/hostRecord.ts`：背包、料理、食材组、收集标记、友邻和愿望单都在 `/account-record` 读和改，问答一个样子；不归哪个账号的，例如堆肥计时，有自己的地址，先后也由 `createHostRecord` 排。页面问的是给它看谁的：点名的账号主机端没有时，收集标记、友邻和愿望单给现在玩的那个（第一个账号会接手没有账号时记的那份），别的给一份空的。流程要给一个账号存，先读的时候（store 的 `read`）问的是从哪一份改起（`toChange`）：这个账号主机端还没有也答得出来，流程不用猜。改了就发 `account-record-changed`，各页面照原来的账号重读；智能体自己写了，或者它的任务结束了，发 `records-written`，这时游戏里可能换了人，没有挑过账号时页面跟过去。知道的时候 store 的 `record` 里才有内容；还没读、读不出来时都是 null，以前读到过的也一样，照它推出来的就都是说不准。页面要接着显示以前的，用 `lastRead`，不照它算什么 | 类型检查：别的文件拿不到原始的读和写；忘了问知不知道的页面编译不过。客户端 `unknownRecord.test.ts`：一样都没问的代码，答的也是说不准。`layers.test.ts`：自己再去问主机端，给一种记录再开一个 store，或者流程照以前读到的去做，会报。每种记录一份用例，没有会报；测试里演主机端的 `stubs/marksHost.ts` 也照用例答，`marksHost.test.ts` 会报 |
| 一份记录还在读、读不出来、没存下，或者有几条读不出来，页面上怎么说 | 客户端 `records/account/recordNotice.ts`：说是哪一份、怎么了，不带主机端或浏览器给的原因，那是给日志看的；几份一样时合成一句（`together`）。六种语言的话在 `i18n/locales/records/`。写在页头下面（`components/ui/PageNotices.tsx`），窗口和弹出的卡片里用 `components/items/RecordLine.tsx`。没存下时，用不着它的页面上弹一句（`createAccountRecordStore` 的 `message`）。不知道的东西页面上没有数字（`utils/uiText.ts` 的 `countText`），也不说没收集：`useHandbookMarks` 的 `marked` 是 null 时，`isMarked`、`countMarked` 答的也是 null，图标变浅、不能点 | 类型检查：给 null 当成一样都没有，编译不过。`layers.test.ts`：别处自己看一份记录的 `error`、`unsaved`，会报。`unknownRecord.test.ts`；少一种语言的名字，`shownAccount.test.ts` 会报 |
| 存档里有一条读不出来怎么办 | 主机端 `entries.rs`，料理记录也用它：其余的照常给页面，读不出来的原样留在文件里，页面说有几条。智能体的 `cooking/record.py` 写同一份料理记录，也原样留着。背包分三层：文件头读不出来，整份不读也不写；一栏读不出来，只有这一栏没有数，主机端在 `unreadable` 里点名，和从没扫描过分得开，再扫描一次这一栏才会换掉它；栏里一格读不出来，算多一格没认准。食材那一栏和食材组有一条不对就整份不读，做菜照着它们来，原因写在 `entries.rs` 里 | 类型检查：`records!` 里的记录只交得出 `Entries`，整份不读的在它的 `Form` 里写着 `whole`；`obsyc-account/tests/account_records.rs` 把每种都试一遍。用例 `tests/fixtures/records/cooking.json`、`tests/fixtures/cooking/inventory_answers.json`：主机端和智能体只改一边会报 |
| 存过的东西，以后每一版都读得出来 | `tests/fixtures/saved/`：各版本真正写出来的文件，发版时由 `scripts/saved_files.py` 添上这一版的，只增不改。旧写法在读的时候换成新的：主机端记录的 `from_earlier`，客户端图鉴的 `renamed` | `tests/test_saved_files.py`、主机端 `obsyc-account/tests/saved_files.rs`、客户端 `savedFiles.test.ts`、程序设置的 `settingsFile.test.ts` 每次都把它们读一遍，少一样会报 |
| 一样东西在记录里按什么认 | 按游戏里的编号。没有编号的，按我们起的短名：友邻、星屿、花（`daisy:white`，编号在 `resource/data/flower_ids.json`）；标签写 `#绿色`。名字会改，也会重。菜在已经发布的料理记录、方案和收集标记里按名字，不改；游戏给菜改了名，就在 `resource/data/cuisine_renamed.json` 加一行「以前的名字 → 现在的」，三边读的时候都换成现在的，谁也不认识的名字原样留着 | 友邻记录：类型检查（`GiftKey`），主机端也不收名字。我们起的短名改了，或者菜改了名没加那一行：客户端 `savedFiles.test.ts`。新的记录，评审人问 |
| 留在这台设备上的东西：旧的、坏的怎么读，没存下怎么办，别的窗口和任务改了怎么跟上，两个页面一起改怎么都留着 | 客户端 `records/device/deviceRecord.ts`。页面不自己存 | 客户端 `layers.test.ts` 的 `OWNERS`；`twoPages.test.ts`：两个页面各改一处，有一处没留下会报 |
| 程序的一项设置：文件里没有时算什么，写得不像样时怎么办，存回去写成什么，新玩家从什么开始 | 客户端 `stores/settings.ts` 的两张清单，一项一行；每一项是什么意思，写在 `types/config.ts` 的 `AppSettings`。外观和布局每个浏览器自己留一份（`stores/appearanceStorage.ts`），存的时候把主机手里的原样还回去 | 类型检查：两处缺了一处通不过。客户端 `settingsFile.test.ts`：以前存过的少了一样，或者改了却没存，会报 |
| 游戏里今天是哪一天，从什么时候开始，下一天什么时候开始，各区服的钟现在几点，菜价什么时候换 | 客户端 `catalog/gameClock.ts`。一天从区服时间 06:00 开始，所以每天夜里有几个小时，电脑上的日期和游戏里的不是同一天。按天记的东西用 `petitServerDayKey` 作键。智能体自己的在 `daily/clock.py`，主机端的在 `crates/obsyc-game-time` | 客户端 `layers.test.ts` 的 `OWNERS`，和 `gameClock.test.ts`。只改了一种语言，评审人看 |

### 任务，和三边互相说的话

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 自动流里一个任务的选项：一开始是什么，填的合不合格，旧版存下的怎么换，怎么变成一次运行的参数；照现在的控制器和资源能不能跑 | 客户端 `tasks/`。哪个文件说哪样，写在 `client/src/tasks/index.ts` 开头 | 客户端 `layers.test.ts`：绕过 `client/src/tasks/index.ts` 的会提醒。另判断一遍，评审人才看得出 |
| 任务怎么开始、停下、收尾，页面刷新后怎么接着看，怎么边跑边读报告 | 客户端 `runs/`。哪种任务用哪一个，写在 `runs/index.ts` 开头 | 客户端 `layers.test.ts`：绕过 `runs/index.ts` 的不过，自己又拼一遍的提醒（`OWNERS`） |
| 照着玩家的一份清单做的任务，做好的什么时候从清单里去掉；刷新、停下、读不到报告时各怎么办 | 客户端 `runs/checklistRun.ts`。没读到最后的报告时先不收尾，玩家再点一次仍读不到、而主机端已经停了，才收尾。从来一共减了多少、最近一次减了多少，和清单存在同一份记录里，开始了哪一次、那以前一共减了多少另存一个键，由它自己减：`records/craftQueue/craftQueueStore.ts` | 客户端 `craftQueueRun.test.ts`：刷新、两页一起看、停下、连不上主机端、智能体中途断了，各一个故事 |
| 智能体的任务怎么开始、怎么报告进度、停下和失败各怎么说，有不认识的参数怎么办 | `layers/l4/task_report.py` 的 `run_task` 和 `TaskReport`；结果属于一个账号的用 `agent/shared/l4/reading.py` 的 `AccountReport`，还要主机端存的用 `KeptReport`。参数在 `layers/l4/task_params.py` | `tests/test_task_cases.py`：参数和报告的格式按用例跑。别的要评审人看 |
| 读到的一份说了什么：是谁的，游戏里有没有显示，收下没有、为什么没收 | 前一半由智能体的 `agent/shared/l4/reading.py` 写，后一半由主机端的 `reading.rs` 写（`Kept`）；客户端是 `records/reading/reading.ts`，页面、`flows/` 和 `runs/scanRun.ts` 都问它 | 用例 `tests/fixtures/tasks/`：只改一边会报 |
| 扫描读到的什么时候存进记录、存给谁，停下、读到一半、不是同一个账号各怎么办 | 主机端 `scan_reports.rs`：任务一结束就存，队列里的下一个任务等它存完，和有没有页面无关；这次该不该存、存过没有、存给谁，由 `reading.rs` 说（`Found::open`、`Opened::put`）；读到的说明什么，由那份记录自己的模块说（背包的 `keep_scan`、`keep_ingredients`，料理的 `keep_recipes`，友邻的 `keep_scan`）。没有成功的扫描，读到的那一部分存不存，由 `scan_reports!` 里那一行写（`Counts`）：背包读完哪几栏就存哪几栏，友邻喜好只有成功才存。没读到 UID 的，没扫完，或者这里知道几个账号时，说不准是谁的，不存。页面用 `runs/scanRun.ts`，只显示主机端说的结果；加进自动流跑的没有页面，没存成的原因、没存下的那一部分，都写进这次运行的日志。同步万象收藏和自动制作还由页面存，做菜用掉的、学会的由智能体边做边写，因为停下来也算数；说不准是谁的时和扫描一样不写 | 用例 `tests/fixtures/tasks/`：页面、主机端和智能体照着同一份跑；`tests/test_task_end_order.py` 看着「存完才开始下一个」。类型检查：存它要的锁和收据只有 `reading.rs` 给得出，绕过去的编译不过 |
| 一份报告是哪一次的：编号（`session`）谁给 | 页面开始的，页面给（`runs/reportRun.ts`）。加进自动流、定时跑的，由主机端在开始任务的那一处给：`obsyc-obsyc` 的 `obsyc-obsyc/src/session.rs`，只给节点写明了要编号的（`resource/pipeline/` 里 `"custom_action_param": { "session": "" }`）。没有编号的任务不开始 | `tests/test_task_cases.py`：节点没写会报；`tests/test_task_end_order.py` 问真的框架这样写认不认得 |
| 同一次扫描会不会存两遍、盖掉后来手改的，存了一半怎么说 | 还是 `scan_reports.rs`：读到的和「这是哪一次」（`last_scan`）一次写进记录，所以同一次认得出来，一份记录不会只收一半；扫描开始以后手改的、删掉的、送礼扣掉的都不盖：每份记录在 `touched` 里记着玩家什么时候动过哪一条（`entries.rs`），`Found::open` 只留下扫描开始以后的，存的时候跳过它们；时间只记到秒，同一秒里改的也算（`account_files.rs` 的 `during`）；停止只算在自己那一次上；回执写不进报告时先存在 `cache/scan-receipts.json`，写进去了才删，主机端启动时先看它，停下的和没存成的不会再收；这份文件坏了，就说不准以前留下的哪一份已经停下，启动时一份都不收，在报告里写明以后换掉它，刚结束的那次照常处理；一次扫描要存几份记录时，存下一份算一份，没存下的写进回执的 `unsaved`；主机端上次没来得及存的，启动时看一次，记录在那以后改过就不存 | `scan_reports.rs` 里各写了一个故事：回执写不下、另外存的回执坏了、两次之间重启、停的是别的任务、换了账号、之后手改、只存下一半 |
| 页面、主机端和智能体互相说什么：任务从哪个节点开始、带什么参数、报告里有什么、存给主机端什么 | 每个任务一份用例，在 `tests/fixtures/tasks/`；每种记录一份，在 `tests/fixtures/records/`。都照页面问的那个地址问和答，桌面端和浏览器一样。三边都照着它跑：`tests/test_task_cases.py`，`taskCases.test.ts`、`recordCases.test.ts`，`obsyc-web/src/cases.rs`。还没有用例的任务，写在 `taskCases.test.ts` 的 `WITHOUT_A_CASE` 里 | 用例：任务和记录没有用例会报，只改一边也会报 |

### 页面

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 有哪些页面，叫什么，在侧栏哪一组，哪些平台能用，换页以后留不留 | 客户端 `components/shell/pages.tsx`，一页一条；侧栏、显示哪一页、网页刷新以后回到哪，都从它来 | 类型检查：缺一项通不过。客户端 `layers.test.ts`：别处又写了三页以上的名字会报 |
| 从一页打开另一页，停在哪一样东西上，再返回来 | 客户端 `components/shell/ShellContext.tsx` 的 `openPage`；能停在哪，写在被打开的那一页的 `PageProps` 里。不离开自己这一页，把别的页面的一样东西叠在上面看（统计里点开一种鱼），从 `components/shell/dialogs.tsx` 取 | 类型检查：带错了东西通不过；返回和留不留由客户端 `shellPages.test.ts` 看着 |
| 一样东西按界面语言叫什么；玩家用自己的语言打了一个名字，说的是哪些东西 | 客户端 `catalog/itemNames.ts`，按中文名查，资料里都用中文名。`gameItemName` 也会换掉一段话里的名字。只有图鉴才有的，例如友邻的介绍，在 `catalog/gameNames.ts` | 客户端 `itemNames.test.ts`。又写了一张名字表，评审人看 |
| 一样东西的图标是哪张 | 客户端 `components/items/itemIcons.ts`，按名字查。图鉴里的东西多认几种叫法，在旁边的 `handbookIcons.ts` | 客户端 `itemIcons.test.ts`。又写了一张图标表，评审人看 |

### 聚合站

| 事 | 位置 | 谁看着 |
| --- | --- | --- |
| 一条信息还算不算数，是谁的，多少钱，什么时候发的，这一类管多久 | 客户端 `catalog/listing.ts`。页面、提醒和愿望单都来问它。同一件事聚合站有几种写法：状态有大写的、带连字符的，时间不写时区，那是中国的时间 | 客户端 `layers.test.ts` 的 `OWNERS`，和 `listing.test.ts` |
| 星空码长什么样：填表时怎么认，通知里怎么写，游戏里怎么输 | 客户端 `catalog/starCode.ts`，一样一个函数。最后一个和智能体的 `agent/star_visit.py` 说的一样 | 客户端 `layers.test.ts` 的 `OWNERS`，和 `starCode.test.ts`。只改了一种语言，评审人看 |
| 一个区服的信息从哪个网站来 | 客户端 `catalog/aggregatorSource.ts`。跟着游戏区服走，没有人选，也不存 | 类型检查：`AggregatorSource` |
| 页面显示哪几条，按什么顺序，一张卡片或者一行是什么 | 客户端 `records/listingFilters/`，因为有一个条件要看玩家收集了什么。按一个词找、按什么排：`catalog/listingSearch.ts`；按商品的标签筛：`catalog/shopTags.ts` | 客户端 `aggregatorView.test.ts`、`shopTags.test.ts`、`aggregatorShopCollection.test.ts` |
| 停在哪个频道，搜什么、筛什么；换频道、换区服、从别的页面带着一个名字跳来时，哪些从头来 | 客户端 `features/aggregator/useAggregatorChannel.ts`。换区服当场就清，第一次提问不会带着上一个区服的词。商店的标签在 `useAggregatorShopFilters.ts`，它们同样跟着区服清 | 客户端 `aggregatorModule.test.ts` |
| 问聚合站什么，告诉它什么，用哪些词 | 客户端 `services/aggregatorService.ts`，用的词在 `services/aggregatorContract.ts`，和主机端的 `obsyc-aggregator` 一样。在它上面的：一份列表的每一页（`aggregatorPages.ts`），谁在卖一样东西（`shopSellersService.ts`），商店里有没有叫这个名字的（`shopCatalogCheck.ts`），玩家自己发的（`aggregatorPosts.ts`） | 类型检查；客户端 `aggregatorService.test.ts` 和主机端的测试。只改了一种语言，评审人看 |
| 发一条、下架、点赞、说要帮忙 | 页面自己，`features/aggregator/`：填好的表单发成什么在 `publishRequests.ts`，对别人的一条做什么在 `useAggregatorActions.ts`。用 `aggregatorMutate` 发出去，结果记在 `records/aggregator/`。下一次再加一件「发出去又要记下来」的事，就该在 `flows/` 里做成一个文件，把这几件一起带过去 | 评审人 |
| 想从别人那里买什么，各买几件，什么时候提醒 | 客户端 `records/shoppingList/`。一样东西按名字认，不管谁在卖。设了提醒的也算在清单里 | 客户端 `layers.test.ts` 的 `OWNERS` 看存的地方；`twoPages.test.ts`、`shoppingList.test.ts` |
| 哪种作物到什么价告诉玩家，哪一段菜价已经说过 | 客户端 `records/priceAlerts/`：一种作物一条，两次换价之间只说一次，各区服分开算 | 同上，和 `priceAlerts.test.ts` |
| 多久去聚合站看一次有没有玩家在等的，查到的什么时候不算数了，一条消息只发一次 | 客户端 `flows/subscriptionChecks.ts`，几种提醒都一样。各自查什么、说什么，各有一个文件：`flows/shoppingReminders.ts`、`flows/priceAlerts.ts`。再加一种就照这两个写，从 `hooks/app/useRuntimeMonitors.ts` 开始 | 客户端 `subscriptionChecks.test.ts`，两种都走一遍 |
| 玩家用哪个身份发，写了一半的是什么，点过谁的赞，说过要帮谁，要看卡片还是列表，读商店用哪个键 | 客户端 `records/aggregator/`，一样一个文件，它们互不相干。浏览器什么都不让存时不提示：页面照手上的接着用 | 和购物清单一样，另外各有一个测试 |

## 现成的

每个功能都要用的小东西，各有一份现成的。先在这里找，不自己写。

| 要做什么 | 用什么 |
| --- | --- |
| 在这台设备上留一样东西，页面跟着它变 | `records/device/deviceRecord.ts` 的 `createDeviceRecord`、`useDeviceRecord` |
| 一份清单、一个队列，没存下也接着用 | `records/device/deviceRecord.ts` 的 `createWorkingCopy`，照着 `records/cropNotes/cropNotesStore.ts` 写。丢掉一次改动，玩家就会在游戏里多花东西的，改用 `createWorkingCopyInTurn`，照着 `records/craftQueue/craftQueueStore.ts` 写：几个窗口碰巧同时改，也一个接一个地存；按存着的决定一件收不回来的事，用它的 `inTurn` |
| 每个账号留一份；挑看哪个账号的 | `records/account/accountRecord.ts` 的 `createAccountRecordStore`；`records/account/useAccountChoice.ts`，交给 `components/ui/AccountPicker.tsx` 画，再放进页头的 `account`：手机上它自己占一行，不挤掉页签 |
| 主机端记着、不归哪个账号的一样东西 | `records/account/hostRecord.ts` 的 `createHostRecord`，照着 `records/fertilizerTimer/fertilizerTimerStore.ts` 写 |
| 说一声成了、没成 | `utils/notifyToast.ts` |
| 跟玩家说是哪个账号 | `records/account/accountName.ts` 的 `accountName`，遮住 UID 中间几位 |
| 点一下就改，改完能撤销 | `components/ui/undoToast.ts` |
| 改之前先问一句；别的弹窗 | `components/ui/ConfirmDialog.tsx`；`components/ui/DialogFrame.tsx` |
| 开关；填数的框 | `components/ui/FormControls.tsx` 的 `SwitchButton`；`NumberInput` |
| 写出是什么时候；写一串名字 | `utils/uiText.ts` 的 `timeText`；`nameList` |
| 是不是客户端现在的账号；主机端有没有这个账号 | `records/account/accountRecord.ts` 的 `isActive`；`isKnown` |
| 在游戏里跑一个任务，知道忙不忙，能停 | 从 `runs/` 取：扫描用 `createScanRun`，照着一份清单做的用 `createChecklistRun`，别的会写报告的用 `createReportRun`，都不是的用 `createWorkbenchRun` |
| 再看一次上次任务的报告 | `createReportRun` 的 `lastKey` 和 `again`，照 `flows/album.ts` 的「重放上次结果」 |
| 任务结束时说不准是谁的，先问玩家再存 | `createReportRun`：`foundFor` 先答 null，玩家说了以后用 `keepFor` 存，存好了页面才换过去。能不能直接存、问哪个账号，由那份记录的模块答，照 `records/album/albumRights.ts` 和 `flows/album.ts` |
| 不管开着哪一页都要一直跟着做的 | 从 `hooks/app/useRuntimeMonitors.ts` 开始 |
| 写进运行日志，玩家在屏幕上看得到 | `stores/appStore.ts` 的 `addLog` |
| 起一个不会重复的编号 | `utils/randomUUID.ts` |
| 一样东西叫什么；它的图标；能复制的星空码，旁边带「一键前往」 | `catalog/itemNames.ts` 的 `gameItemName`；`components/items/ItemIcon.tsx`，图鉴里的东西用旁边的 `HandbookItemIcon.tsx`；`components/items/StarCode.tsx` |
| 复制一段文字；用玩家的浏览器打开一个网页；很长的列表，只画屏幕上看得到的 | `utils/clipboard.ts`；`utils/externalUrl.ts`；`components/ui/VirtualRows.tsx` |
| 读智能体写在 `config` 下的一份文字 | `services/localFiles.ts` 的 `readLocalFile`，只有桌面客户端读得到。新的任务不写这样的文件，写报告 |

## 加一样同类的东西，写哪几处

照着最小的那个例子写。漏了一处，最后一列会说。

| 加什么 | 写哪几处 | 照着谁写 | 漏了谁会说 |
| --- | --- | --- | --- |
| 智能体的一个任务 | 它说的那一处的包里四个文件：`l2/` 认画面、对着它做一个动作，`l3/` 把几步连起来，`l4/` 是一次任务和它的报告（`TaskReport`），`wiring/` 把它们装起来、注册任务，动作名照着 `obsyc.craft_queue` 起（`obsyc.next.…` 是早先发布的，留着不改）；还没有那一处的包就建一个，每个文件夹一个 `__init__`。再在 `main.py` 里导入 `wiring` 的那个文件，`resource/pipeline/` 里加一个节点（要写报告的，参数里写上 `"session": ""`），`tests/fixtures/tasks/` 里加一份用例，只从自动流启动、没有页面的写上 `"no_page": true`。物品叫什么、是哪一样、是谁的游戏，都从 `agent/shared/` 和 `layers/` 问；背包里有几件，当参数收进来 | 最小的包 `neighbors/` | `tests/test_layers.py`、`tests/test_agent_entries.py`、`tests/test_task_cases.py` |
| 一种扫描 | 智能体照上面第一行：L3 用 `ListReader` 把清单读完，每一屏上都有事要做的用它的 `pages`，L4 的报告是 `KeptReport`，认账号时选好读不出 UID 怎么办。记录不由它写。主机端：`scan_reports!` 一行，页面就按这个名字读它的报告，它要存进的那份记录的模块里一个 `keep_scan`：用 `Found::open` 打开记录，在 `put` 里去掉玩家刚动过的（`Entries::untouched`），把读到的说明什么改进去、存好；这份记录的 `update` 用 `Entries::by_hand` 说哪几部分是扫描也会填的，交回 `kept` 给的收据。客户端：`flows/` 里一个文件，用 `createScanRun`，玩家能选的写成一个类型（例如 `BackpackChoices`）。用例：三边共用的一份，页面和智能体各一个小文件说自己在里面做什么，能选的每样都选上，要翻页的清单再加一个画它的假游戏 | 扫描喜好：`neighbors/l3/neighbors.py`、`neighbors/l4/neighbor_scan.py`、`neighbors/wiring/neighbor_scan.py`、`flows/neighborScan.ts`，用例是 `tests/fixtures/tasks/`、`client/tests/cases/tasks/`、`tests/task_cases/` 里叫 `neighbor_scan` 的三个；翻页的看 `tests/drawn_lists/backpack.py` | `tests/test_agent_entries.py`、`tests/test_layers_coverage.py`、`tests/test_layers_paged_lists.py`、`tests/test_task_cases.py`，客户端 `taskCases.test.ts` |
| 照着玩家的一份清单做的任务 | 智能体照上面第一行，它的报告每次都写全：到现在为止清单上的每一样做了多少。客户端：清单在 `records/` 自己的模块里，除了加和改，还要有 `now`（清单现在的样子）、`begin`（清单还是开始时那样，才记下这一次；答记下了没有，没记下是为什么：没记下的，主机端拿不到）、`take`（把做好的减掉，同一份报告再来一次什么也不变）、`finish`（这一次收尾了，最后读到的在这时再减一遍）。减了多少和清单一次存完；开始了哪一次、那以前一共减了多少另存一个键，只由 `begin` 写：清单被别的页面的旧数据盖掉时，不管隔了几次，都知道还要减多少。收尾以后别的页面读到更完整的报告，`take` 照样减；`flows/` 里一个文件，用 `createChecklistRun` 把两边接起来。用例和一种扫描一样三处 | 自动制作：`records/craftQueue/craftQueueStore.ts`、`flows/craftQueue.ts`，用例是叫 `craft_queue` 的三个 | 类型检查：清单缺了哪一样；客户端 `taskCases.test.ts`、`twoPages.test.ts` |
| 每个账号一份的记录 | 主机端：一个模块说它有哪几部分、每部分的一条长什么样（`Form`）、怎么改（`update`），`account_files.rs` 里一行说它存在哪、归谁，`records!` 一行。客户端：一个用 `createAccountRecordStore` 的文件。用例：两边共用的一份，`stored` 写明最后存成什么，页面一个小文件说自己在里面做什么；智能体也写这份文件时，用例的 `found` 里放它写出来的样子，照 `tests/test_cooking_record.py` 写一个测试。到处都用同一个名字，不用另加地址。它可能是一个账号最早有的记录时，在 `account_files.rs` 的那一行里写 `makes_known: true`，智能体 `current_account.py` 的 `RECORDS` 里加上它的文件夹；不是时加进 `ANY_RECORD`，有它的文件只说明还有这个账号。`account_choice.json` 加一条当前账号旁边有别人这份文件的，`makes_known` 的再加一条只有这份文件的 | 友邻记录：`obsyc-account/src/neighbors.rs`、`records/neighbors/neighborRecordStore.ts`，用例是 `tests/fixtures/records/` 和 `client/tests/cases/records/` 里叫 `neighbors` 的两个。以前存在浏览器里的交给账号：`records/marks/oldMarksStore.ts` | 客户端 `recordCases.test.ts`，主机端 `obsyc-web/src/cases.rs`，`tests/test_account_choice.py` |
| 页面要问主机端、要它做的一件事 | 主机端：说了算的那个 crate 里的函数，`obsyc-web` 里管这类事的文件里一个处理函数，`protected_routes!` 里它的一行，例如 `get "/fertilizer-timer" => account::get_fertilizer_timer`；表在 `obsyc-web/src/lib.rs`，游戏窗口和任务的在 `obsyc/mod.rs`。写在 `for Host` 的那张表里：桌面端和浏览器问同一个地址，只是中间没有网络（`inside.rs`），所以不用再写命令，名字也只有一个。写在 `for WebState` 的那张表里的是：只有浏览器才问的；回答不是 JSON 的，例如图片；桌面端在 `client/src-tauri/src/commands/` 里另有命令的，由 `query`、`command` 去选，它在那里能做的更多，也只有命令知道是哪个窗口在问。不许别的电脑做的，还要写进 `obsyc-web/src/session.rs` 的 `require`。地址再写进 `HOST_API.md`，给写脚本的人看。没做成的原因里有这台电脑上的文件，不能告诉浏览器时，处理函数用 `withheld`，桌面端照样看得到。客户端：页面不自己问。主机端存着的东西，由 `records/` 里一个文件用 `createHostRecord` 去问：改动一次接一次地发，别处改了再读一遍（`obsyc-obsyc/src/events.rs` 的 `CoreEvent`，和 `utils/hostClient.ts` 的 `JOURNAL` 里它的名字）；别的由 `services/` 里一个文件去问。两边都用 `utils/hostClient.ts` 的 `apiGet`、`apiPost`、`apiPut`、`apiDelete`。主机端同时处理几个请求：两次换了先后会错的，后一次等前一次的回话再发 | 正在发酵的那桶肥什么时候好：`obsyc-app/src/fertilizer.rs`、`obsyc-web/src/account.rs`、`records/fertilizerTimer/fertilizerTimerStore.ts` | 类型检查：`for Host` 的处理函数去要配对，或者事件没有传出去。客户端 `layers.test.ts`：页面自己问，不从 `utils/hostClient` 去问，或者改动没有经过 `createHostRecord`；`hostAddresses.test.ts`：地址、命令或者事件不存在，或者桌面端问不到。`obsyc-web` 的测试：没配对就能问到的地址，网络上来的请求冒充桌面端，`HOST_API.md` 里没有的地址。只许主窗口、只许这台电脑做的，换了先后会错的，不该告诉浏览器的原因，要靠评审 |
| 留在这台设备上的一样东西 | `records/` 里一个文件，用 `createDeviceRecord` 写明键，和怎么从存下的读出来：一串东西用 `listOf`，按名字或编号记的用 `mapOf`，它们跳过读不出来的那一项，存的时候照样留着。页面用 `useDeviceRecord` 看，用它的 `change` 改：给的是怎么改，拿到的是现在存着的；没存下就是没改，玩家会看到提示，页面不用管。再在 `client/tests/savedFiles.test.ts` 里存一次，写明怎么读：发版以后，每一版都要读得出来；在 `client/tests/twoPages.test.ts` 里加一行，两个页面各改一处，两处都要在 | 礼物推荐的选项：`records/giftPlan/giftPlanOptionsStore.ts`；一串东西：`records/album/albumCorrectionsStore.ts` | 客户端 `layers.test.ts`：自己碰浏览器的存储，或者流程、页面自己定一个键，会报；`savedFiles.test.ts`、`twoPages.test.ts`：新的键没写在那里会报 |
| 常驻辅助多帮一样 | 智能体：`action/assist/kinds/` 里一个文件，里面一个 `Help`，说自己多久看一次、看到画面做什么、做完多久再看，是不是忙了一阵（`Look.TOOK_OVER`）；`kinds/__init__.py` 里加三行，表里、import 里、`KINDS` 里各一行。`action/assist/hands.py` 里的动手办法都不合适，就在那里添一个。开关：`resource/pipeline/exploration.json` 里一个节点，`tasks/Exploration.json` 里它的选项，文案在 `resource/i18n/`，`docs/*/protocol/interface-schema.md` 的选项表里一行。客户端的卡片：`types/exploration.ts` 和 `features/assist/ResidentAssistModal.tsx` 的 `ASSIST_ITEMS` 各一行，`i18n/locales/` 六种语言的 `residentAssist.features` 里，在它的键下面写名字和说明（`label` 和 `hint`）。`tests/test_assist_stories.py` 里写一段故事，说玩家看得到的，再在那里的 `PACE` 和 `SAID` 里各加一行，它数的东西加进 `test_the_statistics_name_every_kind_of_help_also_those_that_are_off`，`tests/assist_stories/chance.py` 的 `SWITCHES` 里加上它的名字；有自己的识别，就在 `tests/assist_stories/outside.py` 里给它一个替身，看到的东西在旁边的 `Screen` 里起个名字，再在 `chance.py` 里加一行，让它时不时出现。别的循环自己会管：截图、大家共用一张、等、停、统计里的计数，还有游戏前面有别的窗口，或者开着自动对话又正在对话的时候，画面不给它看。自动对话关着就没有人看是不是在对话，所以它按键以前先问 `talk.hides` | 自动跳跃：`action/assist/kinds/jump.py`，故事 `test_one_jump_for_each_prompt_however_long_it_stays` | `tests/test_assist_kinds.py`：没写 `look`，缺了开关、选项、文档里的那一行、卡片、哪种语言的名字或说明，或者表里的一行，一样用了另一样，或者照任务的办法去点。`tests/test_i18n_integrity.py`：少了一种语言 |
| 程序的一项设置 | `types/config.ts` 的 `AppSettings` 里一行，写明是什么意思；`stores/settings.ts` 的 `SAVED_AS_IS` 里一行，写明文件里没有时算什么，例如 `nightMode: { fallback: false }`。在文件里叫别的名字，或者要照着别的算的，写在 `SAVED_OTHERWISE`。页面用 `useAppStore` 看，用它的 `changeSetting` 改；改了还要通知主机、换主题的，才在 `stores/app/` 里给它写一个专门的函数，叫 `set` 加上它的名字；有了那个函数，`changeSetting` 就不再收它。在 `settingsFile.test.ts` 的 `CHANGED` 里给它一个别的值。主机端 `obsyc-config` 的 `web.rs` 里，`SETTINGS` 加上它的名字：浏览器里才改得了，导出配置时才带得走；不该给浏览器的，在 `settingsFile.test.ts` 的 `NOT_IN_A_BROWSER` 里说为什么 | 「删除操作需要二次确认」：`confirmBeforeDelete`，页面是 `InteractionCard.tsx` | 类型检查：`AppSettings` 和清单缺了一边，缺省的值不对，有专门的函数却用了 `changeSetting`。客户端 `settingsFile.test.ts`：`CHANGED` 里没有它；主机端没有它，也没说为什么 |
| 一本能标收集的图鉴 | 它的资料旁边写明有哪些东西、在记录里叫什么（`id`，发布以后不改），页面用 `useHandbookMarks`。万象收藏里也有它时，`records/album/albumSync.ts` 的页签和各组各一行；扫描背包看得到它的东西时，主机端 `marks.rs` 的 `handbook_of` 说是哪一本 | `catalog/handbookCreatures.ts` 的 `creatureHandbook` | 类型检查，客户端 `handbookMarks.test.ts` |
| 列表的一个筛选条件，只看东西是什么样的 | 怎样算符合，写在 `catalog/` 里它的资料旁边；不筛的时候是什么，写在 `records/` 里那份列表的文件。页面的筛选里一个控件，和六种语言的文案 | 菜谱用哪种厨具：`catalog/recipes.ts` 的 `filterRecipes`，`records/recipeFilters/recipeFilters.ts` 的 `NO_FILTERS`，控件在 `features/cooking/CookingRecipeFilters.tsx` | `tests/test_i18n_integrity.py`：少了一种语言。忘了写怎样算符合，没有东西会说 |
| 列表的一个筛选条件，要看玩家有什么、做到哪了 | 怎样算符合和不筛的时候是什么，都在 `records/` 里那份列表的文件；要看的记录由页面读好交给它，还没读到时算不知道，不算没有。控件和文案同上 | 菜谱的「库存可做」：`records/recipeFilters/recipeFilters.ts` 的 `matchingRecipes` 和 `matchesStatusFilters` | 同上。`catalog/` 里拿玩家的东西当参数，`layers.test.ts` 会提醒 |
| 列表怎么显示：格子还是一行，面板开着没有 | 只在它的页面里，不进 `records/` | 菜谱：`features/cooking/useRecipeFilters.ts` 的 `layout` | 评审人 |
| 自动做菜的一项设置，或者一类要留的食材 | 见料理框架的[扩展方式](cooking-framework.md#扩展方式) | 同左 | `plan_cases.json` 和 `stock_cases.json` 的用例 |
| 做菜时看到的一件事，或者为了别的事做菜 | 见料理框架的[扩展方式](cooking-framework.md#扩展方式)：认它一处，看得到它的那几步各一行，L4 一个模块说它算什么 | `CookRun.used`；`ExplorePlan` | `tests/test_cooking_task.py`：看到了没人听；`tests/test_cooking_stove.py`：一道菜换着食材做几次，合起来漏了它；类型检查：`Plan` 答得不对 |
| 一个花系，或者花系里的一种花色 | 客户端 `catalog/flowerHybrid.ts` 里的花系、花色和配方，别处有哪些花都从这里数；品质、售价、从哪来在 `data/handbook/flowerDetails.json`，染发的用色在 `data/handbook/flowerHairDye.json`，游戏里的编号在 `resource/data/flower_ids.json`。别的语言的名字由 `scripts/sync_handbook_locales.py` 和 `scripts/sync_handbook_vi_names.py` 取来，英文的花系名写在 `catalog/flowerLabels.ts`。要扫描得到、摆得了，再用 `scripts/build_flower_atlas.py` 重做图样 | 矮牵牛 `petunia` | 类型检查：少了英文名。客户端 `handbook.test.ts`、`handbookIds.test.ts`、`flowerInventory.test.ts`、`flowerHairDye.test.ts`。图样没有重做，没有东西会说 |
| 一种作物 | 客户端 `catalog/cropPlantingData.ts` 的 `CROP_CATALOG`，和 `data/handbook/cropDetails.json`；第一茬不是一天熟的，还要在 `catalog/cropPlannerData.ts` 里写明核对过的天数 | 小麦 | 客户端 `cropPlannerData.test.ts`、`handbook.test.ts` |
| 任务选项的一个专用控件 | `components/options/` 里一个文件：占着一个字段的收 `FieldControlProps`，放在几个选项旁边的按钮收 `ChoiceControlProps`；`specialControls.tsx` 的清单里一行，说它管哪个选项。编辑器不用改，选了什么也由它存，控件自己不存东西。文案六种语言 | `MovementStepsEditor.tsx`；`CastAimResetButton.tsx` | 客户端 `specialControls.test.ts`：清单里的一行等不到它的选项，或者一个选项有两个。`layers.test.ts`：控件自己存了东西。`tests/test_i18n_integrity.py`：少了一种语言 |
| 一个页面 | 自己的文件夹，放在 `features/` 下；名字和别的文案也在自己的文件夹里，放在 `i18n/locales/` 下，每种语言一个文件，程序自己找得到，六种语言的大文件都不用改；文案的键以文件夹的名字开头，例如 `records/` 里的 `unread` 是 `records.unread`；`components/shell/pages.tsx` 里一条，说它叫什么、图标、在侧栏哪一组、哪些平台能用、显示哪个组件。页头用 `PageHeader`，「返回」自己就有。要能从别的页面打开到某一样东西上，就在自己的 `PageProps` 里写明是什么，那边用 `openPage`。东西怎么显示放 `components/items/`，关于玩家的问题在 `records/` 里回答，不从别的页面引用 | 星海：`features/starsea/StarseaPage.tsx`。文案的文件夹：`i18n/locales/records/` | 类型检查：那一条缺了哪一项，打开到的东西对不对。客户端 `layers.test.ts`：没有登记，引用了别的页面；`shellPages.test.ts`：没有名字。`tests/test_i18n_integrity.py`：少了一种语言，越南语可以缺 |
| 聚合站再多一个频道 | `catalog/listing.ts` 的 `CHANNEL_ENDPOINT_MAP`，再照类型检查说的补：这里的一条怎么下架、用哪种凭证（`services/aggregatorPosts.ts`），网站上的地址，表单和它的草稿。六种语言的名字：`aggregator.channels` | 求购物品：`wanted` | 类型检查 |
| 聚合站上再有一样东西，到了就告诉玩家 | `flows/` 里一个文件：什么时候该查、问什么、说什么，交给 `useSubscriptionCheck`；玩家在等的是什么，放 `records/` 的一个模块；`hooks/app/useRuntimeMonitors.ts` 加一行；主机端加一种 `kind` | `flows/priceAlerts.ts` 和 `records/priceAlerts/` | `kind` 有类型检查；只发一次，由客户端 `subscriptionChecks.test.ts` 看着，要先加进那里的清单 |

下面这些测试和类型检查看不出来，写和评审的时候要问：

- 这件事已经有归属了吗？先在上面的几张表里找，有就去问它，不再判断一遍。
- 页面或者按钮自己判断了什么吗？换一个页面也要这样判断的，放进管它的模块，页面只问、只摆。
- 说「没有」，凭什么？没看全就只能说「没看到」，还没读到的记录也不是空的。
- 说「没动」，输入发出去了吗？说「存好了」，看过结果吗？
- 这是谁的记录？页面打开以后游戏换了账号怎么办？记住的结果（`useMemo`、`useCallback`）有没有跟着账号变？
- 存的是这次改的那几样，还是页面上的整份？整份会盖掉别的窗口刚改的。
- 认一样东西用的是编号还是名字？名字会改，也会重。
- 写死的位置是在哪张图上量的？窗口不是 16:9 时还对吗？
- 识别的门槛为什么改？拿哪些画面试过，会不会把别的也认进来？
- 监听、定时器和打开的文件，谁来收？
- 改了一种语言里的规则，另一种语言读的那份用例加了吗？
- 会不会盖掉玩家还没存下的东西？会，就要能撤销，或者先问一句。

## 词汇

同一件事只用一个词，新文件的名字也照这里起。「一个新文件放哪」里的文件夹和包，文件名用了 cuisine、bag 这几个词，那两个测试会说该用哪个。最后一列已经发布，不改。

| 事 | 用 | 不用 | 已发布，保留原样 |
| --- | --- | --- | --- |
| 料理 | cooking | cuisine | `config/cuisine/`、`obsyc-cuisine-*` |
| 菜谱；做出来的菜；要做的清单；制作队列 | recipe；dish；plan；queue | | |
| 灶台上的菜谱列表、食材列表 | recipe list、ingredient list | catalog、inventory | |
| 游戏资料 | catalog | | |
| 存下的库存；能用的库存 | inventory；stock | | |
| 背包 | backpack | bag | `/bag-scan`、`cache/bag-scan.json` |
| 万象收藏；图鉴；已收集 | album；handbook；collected | owned | `obsyc-*-owned-v1` |
| 收集标记 | mark | progress、owned、record | |
| 解锁；探索；学会 | unlock；explore；learned | 混用 | 旧清单里的 `target: "unlock"` |
| 品质；熟练度；星级 | quality；proficiency；stars | tier、rarity | |
| 存下来的，在主机端或者这台设备上；页面里拿着的；任务读到的一份；跑一个任务；调用；用几个模块办成的一件事 | record；store；reading；run；service；flow | | |
| 聚合站，别的语言的界面上叫社区市场；上面的一条；它的五个频道 | aggregator；listing；channel | market：那是游戏里作物自己的菜市，菜价在 12:00 和 20:00 换 | `/aggregator/*`、`obsyc.aggregator.*`、`aggregatorSource` |
| 到时间提醒买东西；菜价到了提醒 | reminder；price alert | subscription，或者两个混用 | `itemSubscriptions`、`vegetablePriceSubscriptions`，主机端的 `shopping`、`vegetablePrice` |

## 测试

识别用截图或合成画面；宏和任务用假的下一层，记录输入的顺序和次数；烹饪台另有一组逐帧回放（`tests/test_cooking_stove_replay.py`），场景从稳定版自动做菜的用例复制过来，不依赖稳定版；等待、重看和停下的各处另有单步的用例（`tests/test_cooking_stove.py`）；点了「开始烹饪」以后，同一串画面给灶台和自由烹饪，两边各做什么并排写在 `tests/test_cooking_start.py`。
