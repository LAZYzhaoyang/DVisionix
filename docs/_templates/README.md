# 文档模板使用说明

> 状态: 生效
> 受众: agent / 维护者
> 更新触发: 文档规范变化时
> 相关: [docs/README.md](../README.md)、`docs/contracts/00-conventions.md`

## 1. 元信息头（每篇文档必须）

文件开头（H1 标题之后）固定 4 行：

```markdown
> 状态: 草稿 | 生效 | 归档
> 受众: agent | maintainer | user（可多个）
> 更新触发: <一句话，具体到「什么时候是谁来改」>
> 相关: <稳定 ID 与文档链接，逗号分隔>
```

要求：

- `更新触发` 必须具体可判断（「修改 public API / 配置键 / CLI / schema / 异常时**必须**同步」），不写「按需更新」。
- `相关` 优先引用稳定 ID（`C-xxx` / `DR-xxx` / `ADR-xxxx` / `BUG-xxx` / `LIM-xxx` / `RM-…`），其次文档链接。
- `状态` 取值：`草稿`（未完成）、`生效`（当前有效）、`归档`（仅 archive 目录）。
- 本头由 `tools/check_docs.py` 校验（P6）。

## 2. 写作五原则

1. **事实来自代码/测试**：每条关键声明应能指向 `file:line` 或测试；不确定的写「待验证」，不写「应该」。
2. **引用稳定 ID**：不写「见第 X 章」；用 `C-xxx` / `DR-xxx` / `ADR-xxxx`。
3. **数字只在 `docs/todo/status.md`**：测试数、覆盖率、文件数、组件数、性能值不散落在其它文档。
4. **更新触发具体**：让下一个维护者知道「改什么代码时必须回来改这篇」。
5. **不重复**：同一事实只有一个权威位置；其它文档链接过去。重复 = 漂移的开始。

## 3. 模板索引

| 模板 | 用于 |
|---|---|
| `architecture.md` | `docs/architecture/*.md` |
| `contract.md` | `docs/contracts/*.md` |
| `domain-rules.md` | `docs/domain/*.md`（规则文件） |
| `adr.md` | `docs/decisions/NNNN-*.md` |
| `guide.md` | `docs/guides/*.md` |
| `local-agents.md` | 各目录 `AGENTS.md`（≤15 行） |

## 4. 评审清单（写完自查）

- [ ] 元信息头 4 行齐全且「更新触发」具体
- [ ] 所有相对链接可点击（无失效路径）
- [ ] 引用的 `C-/DR-/ADR-/BUG-/LIM-` ID 存在
- [ ] 数字类声明已改为链接 `docs/todo/status.md`
- [ ] 与旧文档的关系已登记（合并/拆分/替代；新增则更新索引）
- [ ] 没有把「计划/未实现」写成「现状」
