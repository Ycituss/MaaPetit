# Obsyc User Agreement

Version 1.0 | Revised December 22, 2026

This Agreement is entered into between you and the Obsyc Project Team ("the Team") regarding your use of the Obsyc client, companion services operated by the Team, and official project communities. Before confirming, please read this Agreement and the [Risk Disclaimer](risk-disclaimer.md), and review the [Privacy and Telemetry Policy](privacy-policy.md).

> [!IMPORTANT]
> Obsyc is an independently developed, free, open-source tool. Using automation features may result in penalties against your game account, including suspension or permanent bans. The Team does not guarantee "anti-ban" protection and cannot overturn penalties imposed by the game operator. **You may decline all optional telemetry and still use features that do not depend on telemetry.**

## 1. Scope and Acceptance

1. In this Agreement, "Obsyc" refers to official client builds distributed through channels published in the [project repository](https://github.com/Ycituss/Obsyc) or on the [project website](https://www.ycitus.cn/). "Companion services" refers to update support, issue feedback, diagnostics/telemetry, and official community channels actually operated by the Team. Third-party online services not operated by the Team (such as community market aggregators, online redeem code directories, and MirrorChyan) are governed by their own terms and privacy policies. Available features vary by version, platform, and your settings.
2. Obsyc is independent of the developer, publisher, and operator of *Petit Planet*. The Team cannot grant any license to use the game on behalf of the game operator; you remain responsible for reviewing and complying with applicable game terms of service and rules.
3. This Agreement takes effect between you and the Team once you actively check and confirm acceptance, serving as the condition for using automation features in official release packages and companion services operated by the Team. You may request clarification before accepting, or decline and exit setup. Rights to merely receive or run unmodified open-source code are governed by Section 2. **Reading the Privacy Policy, acknowledging risks, or accepting this Agreement does not constitute consent to optional telemetry or data uploads.**
4. You should have civil capacity appropriate to your use. Minors should read this Agreement together with a guardian and obtain guardian consent where required by law. Handling of personal information of minors under 14 years of age is governed by Section 7 of the Privacy Policy and applicable child-protection rules.

## 2. Free Software and Open-Source License

1. Obsyc itself is completely free. The Team does not sell activation keys, license codes, lifetime memberships, or "anti-ban" services. Official releases are available from [GitHub Releases](https://github.com/Ycituss/Obsyc/releases). Third-party services such as MirrorChyan may charge for accelerated downloads, which is never required to use Obsyc.
2. Project source code is provided under the [GNU Affero General Public License v3.0 only (`AGPL-3.0-only`)](https://github.com/Ycituss/Obsyc/blob/main/LICENSE). You may run, study, modify, and redistribute the code in accordance with the license. Distributing copies or offering network interaction with modified versions requires complying with applicable notice-retention and source-availability obligations.
3. **This Agreement does not restrict rights already granted by the open-source license.** Merely receiving or running an unmodified program does not require accepting this Agreement to obtain the open-source license. Where code-licensing provisions conflict with the license, the license prevails. Bundled third-party components, models, images, and assets remain subject to their respective notices in [THIRD_PARTY_NOTICES.md](https://github.com/Ycituss/Obsyc/blob/main/THIRD_PARTY_NOTICES.md) and the repository `licenses/` directory.
4. Holding a license to use or redistribute the code does not grant agency, endorsement, or technical support from the Team. Third parties must not collect payments, make guarantees in the Team's name, or mislead users into believing a modified build was published by the Team.

## 3. Feature Use and Local Operation Authorization

1. You may independently use offline handbooks and planning workbenches for crops, flowers, cooking, neighbors, creatures, and Starsea. When running daily claims, auto-fishing, 3D navigation, auto-cooking, auto tree chopping, or Resident Assist, the client captures the game window, recognizes UI text or listens to game audio as needed, reads display and graphics parameters where necessary, and simulates keyboard and mouse input. Screen capture may run continuously while connected. You may stop tasks, disable Resident Assist, and disconnect at any time.
2. **Before starting tasks, verify the target window, game account, task order, consumption limits, and execution rules.** Once scheduled runs, auto-run on startup, or crash recovery are enabled, the client may start or resume actions automatically when conditions are met without per-run confirmation. You may cancel schedules and stop active tasks at any time.
3. Before enabling LAN Web control, headless daemon mode (`obsycd`), bot commands, AI Assistant (MCP), or other remote features, verify paired devices, network trust, and write permissions. Authorized devices or accounts may view screens and logs, modify settings, or start tasks. Closing a browser tab or minimizing the client does not necessarily stop running tasks or revoke pairing.
4. OS screen capture, accessibility, input control, and administrator privileges are managed through your operating system. Denying or revoking a permission may disable features that rely on it. Allowing local capture, audio analysis, or display inspection does not authorize uploading screenshots, audio, or configuration to the Team.

## 4. Development Boundaries and Community Conduct

In accordance with the [Permanent Non-Goals Statement](../develop/non-goals.md), the Team manages feature requests and contributions and does not build, integrate, or indirectly provide the following seven capabilities:

1. Desktop virtualization/twinning, independent background execution, or multi-instance parallel management;
2. Automated completion of main storyline quests or similar automated account-progression features;
3. Automatically discarding backpack items during fishing or similar automated inventory disposal;
4. Disabling automatic updates or permanently locking to historical versions;
5. Importing external images into the in-game photo album or replacing in-game image assets;
6. Reading, modifying, injecting, or otherwise accessing game process memory;
7. Extracting, parsing, persisting, or reusing game account login sessions or credentials across processes.

> [!NOTE]
> Certain UI-only reward-claim tasks temporarily borrow the cursor when the game window is behind other windows. This is a foreground simulated-input compatibility behavior and is not independent background execution or multi-instance management under item 1.

When using Team-operated services and project communities, you must not impersonate others, unlawfully obtain account information, disrupt service operation, or organize bulk account farming or commercial piloting that harms other users. Promoting, distributing, soliciting, or selling unreviewed third-party patches, modified clients, or memory-reading tools is prohibited in official community groups.

Under published community rules, the Team may remove content, restrict posting, remove accounts from groups, or limit access to related services proportionate to the violation. You may request review through the contact channels published in the project repository. Community enforcement does not alter rights granted under the open-source license.

## 5. Updates, Service Changes, and Discontinuation

1. To maintain version consistency and timely security fixes, official clients published by the Team do not provide an option to disable automatic updates or lock to older versions. **Some platforms (such as Windows desktop) automatically check for, download, and install updates and restart when tasks are idle;** platforms with manual confirmation flows (such as macOS) prompt separately. Choose an appropriate release channel (stable or beta) and back up important settings regularly.
2. Game updates, dependency changes, or maintenance may pause, modify, or discontinue certain features. Where reasonably practicable, the Team will give advance notice of major changes and data-export options, without guaranteeing a fixed release cadence or permanent backward compatibility.
3. You may stop using companion services at any time, unpair Web devices, revoke notification, bot, and third-party AI integrations, back up desired records, and uninstall or remove the application directory. Deleting the directory may not remove separately exported files, credentials stored in the OS credential store, or records retained on servers. See the [Privacy Policy](privacy-policy.md) for local cleanup and server deletion procedures.

## 6. Changes, Contact, and Dispute Resolution

The Team will publish revised versions with updated version numbers and revision dates via the client, project repository, or project website. Material changes to rights or obligations will be highlighted for renewed confirmation. Changes affecting optional personal-data processing follow the Privacy Policy.

For questions about this Agreement, services, or community actions, please contact a group administrator via the latest official user groups listed under [Community & Feedback](https://github.com/Ycituss/Obsyc/blob/main/README.en.md#community--feedback) in the repository (who will forward requests to the Team), or use any private contact channel published in the repository or on the project website. Do not post private account or personal information in public chats or public GitHub Issues.

This Agreement is governed by the laws of the People's Republic of China, without prejudice to mandatory statutory protections applicable by law. Disputes may be resolved through negotiation, regulatory complaint, or litigation before a competent People's Court. If any clause is held invalid or unenforceable, the remaining independent provisions remain in effect.

**Confirmation Statement**: I have read and agree to the Obsyc User Agreement, and understand the terms governing automated operations, software updates, and companion services.

**Obsyc Development and Maintenance Team**
