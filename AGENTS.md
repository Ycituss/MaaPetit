# AGENTS.md

写给在这个仓库里改代码的 AI 和人。动手前读完这一页就够了，别的文档照这里的指引去查，不用通读。

Obsyc 是《星布谷地》的小助手。它看游戏画面、模拟键鼠，替玩家做日常、钓鱼、做菜、扫描背包；另外有一套不开游戏也能用的图鉴和规划页面。它不读游戏内存，不注入，不改游戏文件。要靠这些才做得到的功能不做，见 `docs/zh-cn/develop/non-goals.md`。

## 1. 代码分成三块

| 块 | 在哪里 | 用什么写 | 管什么 |
| --- | --- | --- | --- |
| 智能体 | `src/obsyc/agent/` | Python 3.12 | 看游戏画面，在游戏里动手 |
| 客户端 | `client/src/` | TypeScript、React 19、Zustand | 玩家看到的页面，桌面窗口和浏览器用同一份 |
| 主机端 | `client/src-tauri/` | Rust、Tauri 2、Axum | 启动任务，存玩家的记录，回答页面的问题 |

一次任务会经过三块。以「扫描背包」为例：

1. 玩家在页面上点开始，客户端请主机端运行任务。
2. 主机端叫起智能体。智能体一页页看完背包，把看到的写成一份报告。它不写玩家的记录。
3. 主机端把报告存进这个账号的记录。
4. 页面重新读记录，显示出来。

两块都要照着做的规则，写成用例放在 `tests/fixtures/`，两块的测试读同一份。改了一块的规则，用例和另一块也要改。

其他文件夹：

| 在哪里 | 是什么 |
| --- | --- |
| `tasks/`、`options/`、`interface.json` | 自动流（玩家排好的任务清单）里能选的任务。一个任务和它自己的选项在 `tasks/`，几个任务共用的选项在 `options/` |
| `resource/` | 模板图、模型、流水线节点；几块都读的游戏资料在 `resource/data/`，任务和选项的文案在 `resource/i18n/` |
| `tests/`、`client/tests/` | 智能体和客户端的测试。主机端的写在各个 crate 里 |
| `docs/zh-cn/`、`docs/en-us/` | 中文和英文文档，一一对应 |
| `changelog.d/` | 更新日志，一处改动一个文件 |
| `scripts/`、`build/` | 打包、检查、整理资料的脚本，和锁定的版本 |
| `ai/` | 给玩家自己的 AI 用的配置技能，不是开发用的。MCP 工具在 `src/obsyc/mcp/` |

## 2. 动手前，先找到这件事归谁

一件事只在一个地方决定，别处都来问它。改错了地方，玩家在别的页面上看到的就对不上；再写一份，下一个改的人就会漏掉一处。

答案都在 `docs/zh-cn/develop/layered-framework.md`，一件事一行。按关键词搜，读那一行就行，不用读完整页。一行很长，先找到行号，再把那一行读完整。

| 你要做的 | 在那一页搜 | 那一行告诉你 |
| --- | --- | --- |
| 改一件已有的事 | 「要改这件事，去哪里」下面的几张表 | 在哪个文件、哪个函数；改错了谁会报 |
| 加一样同类的东西 | 「加一样同类的东西，写哪几处」 | 每一处写什么，照着哪个例子写，漏了谁会说 |
| 存一样东西、提示、撤销、弹窗、开关、写时间、复制 | 「现成的」 | 用哪个函数。不自己再写一个 |
| 起名字 | 「词汇」 | 同一件事用哪个词 |

「同类的东西」有这些，一样一行：智能体的一个任务；一种扫描；照着玩家的一份清单做的任务；每个账号一份的记录；页面要问主机端、要它做的一件事；留在这台设备上的一样东西；常驻辅助多帮一样；程序的一项设置；一本能标收集的图鉴；列表的一个筛选条件，只看东西是什么样的；列表的一个筛选条件，要看玩家有什么、做到哪了；列表怎么显示：格子还是一行，面板开着没有；自动做菜的一项设置，或者一类要留的食材；做菜时看到的一件事，或者为了别的事做菜；一个花系，或者花系里的一种花色；一种作物；任务选项的一个专用控件；一个页面；聚合站再多一个频道；聚合站上再有一样东西，到了就告诉玩家。

搜的时候可以这样：

```bash
grep -n "主界面" docs/zh-cn/develop/layered-framework.md
grep -n "^| 一个页面 |" docs/zh-cn/develop/layered-framework.md
```

第一条找「主界面」这件事归谁，第二条找加一个页面要写哪几处。

例如：

| 要改的 | 归谁 |
| --- | --- |
| 雪地上认不出主界面 | `src/obsyc/agent/shared/world_hud.py` 的 `shows_world`。每个任务都问它，不在自己的任务里另认一遍 |
| 做菜时一轮做几份、能不能点「开始烹饪」 | `src/obsyc/agent/cooking/stove/l3/cook_policy.py` 的 `CookPolicy` |
| 「所有鱼类」包括哪些 | `resource/data/ingredient_kinds.json`，智能体和客户端都读它 |
| 过场里的「跳过」长什么样，什么时候可以点 | `src/obsyc/agent/shared/cutscene.py` |
| 一次任务算做完、失败还是停止，日志里怎么说 | `src/obsyc/agent/layers/l4/task_report.py` 的 `run_task` |
| 「库存可做」算错了 | `client/src/records/recipeStatus/`，页面只显示它的答案 |
| 今天给哪位友邻送什么 | `client/src/records/giftPlan/` |
| 今天什么时候日切，菜价几点换 | `client/src/catalog/gameClock.ts` |
| 聚合站的一条信息还算不算数 | `client/src/catalog/listing.ts` |

## 3. 新文件放哪

没有现成的归属，才写新文件。按它说的是什么放，不看谁先用到，也不看现在有几个人用。**从上往下问，第一个答「是」的就是。**

### 客户端，在 `client/src/`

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

只能从左往右用，反过来测试不过：

`features/` → `components/options/` → `components/items/` → `flows/` → `runs/` → `tasks/` → `records/` → `catalog/`

- 一个页面不引用另一个页面。两个页面都要的东西，照上面的表往下放。
- `records/` 里一个文件夹是一个模块。别处只用它的 `index`（给它值，它给答案）和 `store`（读和存）。`tasks/`、`runs/` 只用 `index`。
- 页面、`components/items/`、`components/options/` 和 `flows/` 不自己碰浏览器的存储，也不自己问主机端：存东西归 `records/`，问主机端归 `records/` 和 `services/`。留在这台设备上的用 `createDeviceRecord`，每个账号一份的用 `createAccountRecordStore`。设置、统计、自动流和小游戏这几页还有没做到的，眼下只提醒，新写的照这一条来。
- `stores/` 是程序的设置和它现在的状态，`services/` 是要问主机端、要上网、在后台一直做着的。`utils/`、`types/`、`catalog/`、`records/`、`tasks/` 都不用这两个，也不用 `runs/`、`flows/`、`hooks/` 和组件；`stores/` 不用 `services/`、`runs/`、`flows/`；`services/` 不用 `hooks/`、组件和页面。它们要什么，由调用的人当参数交进来。只借用一个类型的不算。
- `components/ui/` 是通用控件，页面和别的组件都能用。它们不知道里面放的是什么，不用上面这一串里的任何一个。
- 加一个页面写三处：它自己的文件夹 `features/<页面>/`，文案的文件夹 `i18n/locales/<页面>/`，`components/shell/pages.tsx` 里一条。

### 智能体，在 `src/obsyc/agent/`

| 问 | 放 | 例子 |
| --- | --- | --- |
| 是一个要走路、一直按着键、吃东西，或者在后台跑的任务吗？ | `action/`。分层的任务还做不了这些，L1 以后做得了再搬 | 砍树，钓鱼，去旅行，常驻辅助（`action/assist/`） |
| 把游戏里的名字都拿掉，它还说得通吗：怎么看画面、怎么点、怎么翻清单，一次任务怎么开始、报告、结束？ | `layers/` | 重新瞄准，翻完一份清单，任务的报告 |
| 说的是物品本身、玩家的账号，或者不止一处会出现的画面，在游戏里的哪一处都一样吗？ | `shared/`，一样东西一个模块 | 名字是哪样东西，当前账号，在不在主界面，背包的面板 |
| 说的是游戏里的某一处吗：在那里看到什么、做什么、要懂什么？ | 那一处自己的包，还没有就建一个 | 灶台 `cooking/`，背包 `backpack/`，万象收藏 `album/`，手工图桌 `crafting/`，友邻的资料 `neighbors/`。最小的是 `neighbors/`，新的照着它写 |

都不是的，例如开关游戏，也放 `action/`。

`layers/` 和 `shared/` 智能体的每个任务都能用；`shared/` 可以用 `layers/`，反过来不行。一处的包里再分层，这些层只给它自己用，包和包之间不互相导入：

| 层 | 管什么 | 例子 |
| --- | --- | --- |
| `wiring/` | 注册任务，把下面几层装起来 | |
| `l4/` | 一次任务：做什么，什么时候停，报告什么 | 扫描背包 |
| `l3/` | 连着几步的操作 | 翻完一份清单 |
| `l2/` | 认得一个画面，对着它做一个动作 | 开着哪一栏，点一张卡片 |
| `layers/l1/` | 眼和手：截图、认字、点、等。只有它接触 `Runtime` | |

`l4/`、`l3/`、`l2/`、`l1/` 每层只用自己和下一层；`wiring/` 在最外面，哪一层都不用它。

最小的例子是 `src/obsyc/agent/neighbors/`，新的包照着它写。

### 主机端，在 `client/src-tauri/`

| 管什么 | 在哪里 |
| --- | --- |
| 桌面窗口、托盘、悬浮窗，只有桌面端才有的命令 | `src/` |
| 玩家的记录、统计、兑换码 | `crates/obsyc-account`，一份记录一个模块 |
| 页面和浏览器能问什么，配对 | `crates/obsyc-web` |
| 任务怎么排、怎么启动和停下 | `crates/obsyc-app` 排，`crates/obsyc-obsyc` 跑 |
| 配置文件、备份、密钥 | `crates/obsyc-config` |
| 聚合站；通知；更新和安装；上报和诊断 | `crates/` 下的 `obsyc-aggregator`；`obsyc-notification`；`obsyc-update`；`obsyc-telemetry` |
| 灵动岛；玩家画的路线；游戏时间；给浏览器看的图片 | `crates/` 下的 `obsyc-island`；`obsyc-routes`；`obsyc-game-time`；`obsyc-assets` |
| 启动和退出、导出日志、清理；没有窗口的服务 | `crates/obsyc-core`；`crates/obsyc-daemon` |
| HDR 截图、鼠标守护、系统的凭据库、读写文件 | `crates/system/` 下的四个 |

谁用谁，见 `docs/zh-cn/develop/architecture.md` 里的图。

### 放错了会怎样

`client/tests/layers.test.ts` 和 `tests/test_layers.py` 会说错在哪、该放哪。测试不过就照它说的改。输出里写着 `Layers (advisory)` 的只是提醒：照它说的放；觉得它不对，在 PR 里说一句，不用改文件。不要为了让它通过去改这两个测试。

## 4. 一定要守的

**智能体**

- **停止要传得出去。** 玩家按停止时会抛 `TaskStopped`，它的父类里有 `ValueError`。写 `except ValueError`、`except Exception` 之前，先写 `except TaskStopped: raise`。
- **不用 `time.sleep`。** 等待用 `Runtime.sleep`，分层的代码里用 `task.wait`，这样停止才打得断。
- **键鼠都经过 `Runtime`**（`src/obsyc/agent/daily/runtime.py`），按键写逻辑名。分层的代码不导入它，经过 `src/obsyc/agent/layers/l1/ops.py` 的 `BasicOps`。位置在 16:9 和 16:10 的窗口里都要对。
- **没看清就说不知道。** 没读到不等于没有，没看全不等于只有这些。猜错了，玩家的东西会被用掉。
- **认错了画面，先要到那一刻的图，再改门槛。** 失败时的图存在玩家电脑的 `debug/on_error/` 和 `debug/vision/`，「导出日志」会带上几张。没有图就说缺图，不猜着改。
- 要吃东西、补体力的，用 `obsyc.agent.stamina.StaminaService`，不自己写。
- 新的任务模块要在 `src/obsyc/agent/main.py` 里导入，不然不会注册。

**客户端**

- 页面上的字在 `client/src/i18n/locales/`，六种语言都写。越南语可以晚一点补，别的缺了测试不过。
- 「读不出来」和「没有」分开显示，没读到的不写成 0。

**玩家已经存下的东西**

- `tasks/*.json`、`options/*.json` 里已经发布的 `name` 不改名，改了，玩家的设置就丢了。
- 存档和浏览器里留下的，换了写法，旧的照样要读得出来。`tests/fixtures/saved/` 里，`v` 开头的文件夹是各版本存过的样子，不改；`today/` 是现在的样子，写法变了跟着改。

**整个仓库**

- 版本号不改：`interface.json`、`client/package.json`、`client/src-tauri/Cargo.toml`、`client/src-tauri/tauri.conf.json`。发版时统一改。
- `CHANGELOG.md` 不改。玩家会注意到的改动，或者想署名的重构，在 `changelog.d/` 里加一个文件，写法见 `changelog.d/README.md`。
- 文档两种语言一起改，正文不写 HTML。新增、移动文档，`docs/nav.json` 一起改。加了玩家看得到的功能，使用手册（`docs/zh-cn/manual/` 和 `docs/en-us/manual/`）也写一句。
- 任务和选项的名字、说明在 `resource/i18n/`，和页面上的字是两套。`zh_cn.json` 和 `en_us.json` 要一起改，另外四种能写就写。
- 不少资料是脚本写出来的，不手改，改脚本或它读的东西再重跑。例如 `resource/data/` 里的 `bag_items.json` 和多数 `.npz`，`client/src/data/handbook/` 里的 `furniture.json`、`clothing.json` 和 `locales/`。动这两个文件夹以前，先在 `scripts/` 里搜一下那个文件名：搜得到，就是它写的。
- 不给 `pyproject.toml` 的 `[project].dependencies` 加 `torch`、`onnxruntime` 这样的大包，推理用 `src/obsyc/agent/ort_ctypes.py`。改了依赖，`uv.lock` 一起改；换了 `resource/model/ocr/`，`build/resource-models.lock.json` 和 `THIRD_PARTY_NOTICES.md` 一起改。
- 游戏截图和诊断图，提交或保存以前涂黑玩家的 UID，两处都要：画面右下角，和游戏内手机标题里名字下面的一行。代码里用 `diagnostics.diagnostic_image(frame, full_frame=True)`。
- 不提交这些：`.build/`、`artifacts/`、`config/`、`logs/`、`debug/`；密钥；本机路径；没有涂黑 UID 的图；你自己的 AI 配置，例如 `CLAUDE*.md`、`AGENTS.override.md`、`.cursor/`、`.mcp.json`。

## 5. 跑哪些检查

先装环境：`uv sync --frozen`，`pnpm --dir client install --frozen-lockfile`。下面的都在仓库根目录跑。

| 改了什么 | 边改边跑 | 交之前跑 |
| --- | --- | --- |
| 不管改了什么 | | `uv run --no-project python scripts/release.py check` |
| 智能体、`scripts/`、`resource/`、`tasks/`、`options/` | `uv run --frozen pytest tests/test_layers.py`，加上你改的那一块的测试 | `uv run --frozen ty check`，`uv run --frozen pytest -n auto` |
| 客户端 | `pnpm --dir client exec vitest run tests/layers.test.ts`，加上你改的那一块的测试 | `pnpm --dir client run build`，`pnpm --dir client test` |
| 主机端 | `cargo test --manifest-path client/src-tauri/Cargo.toml -p obsyc-account --locked`，换成你改的那个 crate | `cargo clippy --manifest-path client/src-tauri/Cargo.toml --workspace --all-targets --locked -- -D warnings`，`cargo test --manifest-path client/src-tauri/Cargo.toml --workspace --locked` |
| 文档、`README.md`、这一页 | | `uv run --frozen pytest tests/test_docs_and_mcp.py tests/test_framework_docs.py` |

- 没有打包过前端时，编译主机端以前先建一个空的 `client/dist/index.html`。
- `uv run --frozen ty check --warn redundant-condition-strict --warn truthiness-test-of-none-union --exit-zero-on-warning --output-format concise` 另外列出可疑的条件判断，只作提示，不会不过。
- `obsyc-web` 里名字带 `publication` 的几条测试，会往 Windows 的凭据管理器里写条目。在自己的电脑上跑，末尾加 `-- --skip publication`；CI 会跑它们。

## 6. 交之前对一遍

- 只改了这件事要改的。看到别的问题，在 PR 里提一句，不顺手改。为了不写出第二份而动到别的文件，算这件事要改的。
- 没有为了通过去改测试、放宽规则。觉得测试错了，写明为什么。
- 前端看得出变化的，PR 里附打包以后的截图，浅色和深色都要。看不出的，单独一行写 `no-ui-change: 原因`，在 PR 里不要用反引号包住它。看得出、但你截不了图的，写明还没有截图；截图那一项检查会一直红着，等有人补上。
- 没有在游戏里跑过的，写「未实机执行」，不写成测过。
- PR 照 `.github/PULL_REQUEST_TEMPLATE.md` 写，写清三件事：改了什么，怎么试的，没试到什么。
- 拿不准放哪、或者动了玩家存下的东西，在 PR 里说出来，让评审的人看。

## 7. 想知道更多

| 要做什么 | 读 |
| --- | --- |
| 改客户端，或者智能体里分层的任务 | `docs/zh-cn/develop/layered-framework.md` |
| 看懂 PR 上的架构检查，和写代码的总原则 | `DESIGN.md` |
| 知道三块怎么配合，隐私的边界在哪 | `docs/zh-cn/develop/architecture.md` |
| 写一个新的自动化任务 | `docs/zh-cn/develop/custom-agent.md` |
| 改料理 | `docs/zh-cn/develop/cooking-framework.md` |
| 改扫描背包、同步万象收藏、自动制作 | `docs/zh-cn/develop/handbook-tasks.md` |
| 写任务清单和流水线的 JSON | `docs/zh-cn/protocol/README.md` |
| 在本地构建和打包 | `docs/zh-cn/develop/build.md` |
| 看测试和 CI 怎么跑 | `docs/zh-cn/develop/testing-and-ci.md` |
| 提 PR，写更新日志 | `docs/zh-cn/develop/contributing.md` |
| 改文档 | `docs/zh-cn/develop/documentation-guidelines.md` |
