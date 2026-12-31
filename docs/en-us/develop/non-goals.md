# Permanent Non-Goals Statement

To define the development boundaries, technical principles, and long-term maintenance stance of Obsyc, and to prevent project capabilities from harming normal gameplay ecosystems, bypassing official management controls, or violating the game's Terms of Service, the Obsyc maintenance team has decided that the following seven features will permanently not be implemented.

## 1. Features Permanently Out of Scope

### 1. Desktop Virtualization and Background Multi-Instance Execution

**Decision: Permanently not implemented.**

Obsyc does not provide desktop virtualization, isolated background execution, or parallel multi-instance management.

These capabilities introduce complex requirements across environment adaptation, process lifecycle management, resource scheduling, and multi-instance state tracking, carrying high development and maintenance costs. Bundling such components also increases package size and system complexity, conflicting with Obsyc's lightweight design and core-feature-first approach.

Users who need separate desktop sessions may explore Windows' built-in virtual desktop capabilities or independent third-party tools such as [DesktopTwin](https://github.com/batvbs/DesktopTwin).

Such third-party software is not part of Obsyc. The maintenance team provides no integration, adaptation, maintenance, or technical support for these tools. Users are solely responsible for evaluating environment compatibility, operational risks, and compliance with the game's Terms of Service.

### 2. Automated Main-Story Progression

**Decision: Permanently not implemented.**

Obsyc does not provide automated main-story completion, automated account progression, or similar features.

Such automation lowers the manual labor required by studios to batch-level accounts and advance progression at scale, fueling grey-market account services.

Obsyc will not expand automation at the expense of a healthy game ecosystem and therefore rejects the development or integration of these features.

### 3. Automatic Inventory Discarding While Fishing

**Decision: Permanently not implemented.**

Obsyc does not provide automatic discarding of backpack items during fishing or similar automated inventory disposal workflows.

Removing manual inventory intervention makes continuous, large-scale automated fishing and boosting services significantly easier to run unattended.

To avoid negative impacts on the in-game economy and normal gameplay order, this project will not implement such features.

### 4. Disabling Automatic Updates

**Decision: Permanently not implemented.**

Obsyc does not provide options to disable automatic updates, permanently pin legacy versions, or bypass update checks.

Allowing long-term fragmentation across historical releases greatly increases the complexity of multi-version maintenance, compatibility testing, bug triage, and user support.

To preserve version consistency, runtime stability, and timely delivery of security and compatibility fixes, Obsyc maintains its update mechanism without an opt-out switch.

### 5. Importing External Images into the In-Game Photo Album

**Decision: Permanently not implemented.**

Obsyc does not provide features to import external images into the in-game photo album, replace local game image assets, or perform similar asset substitutions.

Modifying client data or local game resources raises content-moderation, compliance, and account-safety risks. Such actions may also violate the game's Terms of Service regarding client modification and unauthorized content, exposing accounts to penalties or permanent bans.

Because the maintenance team cannot verify the legality, compliance, or client impact of user-supplied images, nor guarantee account safety for such modifications, these features will not be provided.

### 6. Any Feature Relying on Game Process Memory Access

**Decision: Permanently not implemented.**

This is Obsyc's highest-level technical red line.

Any feature that reads, writes, injects into, or otherwise manipulates game process memory to inspect or alter client runtime state, process data, or internal logic is strictly outside the scope of Obsyc.

Directly tampering with the game process environment and internal memory may violate the game's Terms of Service and trigger client integrity checks or anti-cheat mechanisms.

Obsyc strictly rejects all forms of process memory reading, memory writing, DLL or code injection, and derivative techniques, regardless of whether they are proposed for optimization, performance gains, or data extraction.

### 7. Any Feature That Extracts Account Login State

**Decision: Permanently not implemented.**

This is Obsyc's account-security red line.

Account login states, authentication credentials, and session tokens are highly sensitive security assets. Improper collection, storage, or transmission can lead to credential leaks, unauthorized session access, or complete loss of account control.

If abused, login-state extraction mechanisms can also enable unauthorized commercialization, session hijacking, and other harm to player accounts.

Following the principle of least privilege and strict account-security requirements, Obsyc does not extract, parse, persist, or reuse game account login state across processes, nor does it accept indirect implementations bundled under other features.

## 2. Scope of Enforcement

All seven items above are permanently excluded from Obsyc's development scope and carry lasting effect:

1. **Permanent exclusion**: None of these items will be scheduled for current or future releases, regardless of version milestones, architectural refactors, or accumulated user requests.
2. **Feature requests**: Feature proposals, enhancement requests, and design pitches covering these items will not be accepted.
3. **Contribution review**: The maintenance team reserves the right to decline any commit, pull request, or derivative implementation involving these items without merging.
4. **No workarounds**: These boundaries will not be bypassed indirectly via other modules, auxiliary calls, third-party wrappers, or alternative implementations.

## 3. Project Stance

Obsyc holds that technical feasibility alone does not justify implementing a feature.

Development decisions weigh game ecosystem health, player rights, account security, maintenance cost, and long-term sustainability rather than chasing feature count or maximum automation.

For capabilities that encourage grey-market abuse, impose disproportionate maintenance burdens, violate the game's Terms of Service, or cross client security boundaries, Obsyc maintains an unequivocal refusal that will not change based on individual requests or short-term technical convenience.

The maintenance team will continue focusing on core features, maintaining stability, maintainability, and long-term sustainability within clear technical boundaries.

## 4. Effective Date

This statement takes effect upon publication and serves as the long-term reference for Obsyc development, contribution review, and community request triage.

Thank you to all users and contributors for your understanding and support.

**The Obsyc Maintenance Team**
