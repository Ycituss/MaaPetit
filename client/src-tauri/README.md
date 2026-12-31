# Obsyc Rust workspace

桌面入口 `mxu` 和无头入口 `obsyc-daemon` 负责组装服务。两者都可以启动
`obsyc-web`，退出时先关闭监听，再清理自动化实例、鼠标守护和遥测。
HTTP 和 WebSocket 的协议由 Web 层维护，桌面端的页面也按它的地址问，只是中间没有网络
（`obsyc-web/src/inside.rs`）。桌面专有命令的参数名与事件名由桌面入口维护。

按地址能要什么，见[宿主的接口](HOST_API.md)。

## 代码位置

下表省略了库名的 `obsyc-` 前缀。对外接口在各库的 `src/lib.rs` 中定义或显式导出。

| 库 | 职责 |
| --- | --- |
| app | 任务计划、Agent 约束、无人值守执行和持久化定时调度 |
| assets | 项目媒体与受控背景图导入、读取 |
| web | Axum 路由、WebSocket、静态资源、监听生命周期和端口查询 |
| core | 宿主退出、系统命令、文件导出、清理策略 |
| obsyc | ObsycFramework 加载、实例、任务、Agent、截图订阅、事件总线 |
| hdr | WGC、D3D11、原生控制器代理与关联对象的生命周期 |
| platform | 运行时标识、子进程启动、进程查询、鼠标守护 |
| storage | 目录解析、路径规范化、原子写入、限制大小的 JSON 读取 |
| config | 应用配置、备份恢复、凭据迁移与元数据 |
| credentials | 各操作系统的原生凭据库 |
| account | 账号状态、钓鱼与收获记录、兑换码目录和状态汇总 |
| aggregator | 聚合查询、写入、图标、请求合并和缓存 |
| telemetry | Sentry、运行诊断、截图脱敏、证据归档与上传 |
| notification | 宿主通知渠道、QQ 绑定与投递结果 |
| routes | 桌面路线编辑器的内置与用户路线文件 |
| update | 官方发布查询、下载校验、解压与补丁安装 |

## 跨库约束

- 宿主直接使用所属库的接口。修改业务规则时，同时检查桌面 IPC 和 Web 路由是否消费相同结果。
- `obsyc` 负责协调任务启动与更新安装。检查正在启动的任务、检查正在运行的任务和取得安装许可必须在同一临界区内完成。下载和安装文件的代码位于 `update`。
- `account` 和 `config` 在变更成功时调用宿主提供的回调。下载进度只由桌面端发送给 WebView。
- `storage` 的运行目录覆盖由 daemon 在启动期注入。调试构建根据该库的清单位置寻找仓库根目录，移动目录时一并检查开发环境路径。
- Cargo 共享版本集中在根清单。各库声明自身需要的 Tokio、网络和系统特性。发布校验按 `workspace.members` 中的路径逐一读取清单，新成员使用显式路径并继承工作区版本。

## 本地检查

在 `client/src-tauri` 运行。先单独检查所改库，避免其他成员启用的 Cargo 特性掩盖依赖遗漏。

```powershell
cargo check --locked -p obsyc-aggregator --all-targets
cargo test --locked -p obsyc-aggregator
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

检查 release 构建前先准备好 `client/dist`，Web 服务会嵌入这些文件。
使用 `cargo check --workspace --locked --timings` 预热后再修改目标库，
对比 Cargo 输出中的重新检查列表和 `target/cargo-timings` 下的报告。
