# 开发约定

## 注释

**禁止行尾注释**：说明性注释一律单独成行，写在对应代码的上方，缩进与代码一致。

```python
# 正确
# 每 2 个字符一块，制造真实感的增量
for start in range(0, len(text), 2):
    ...

# 错误
for start in range(0, len(text), 2):  # 每 2 个字符一块，制造真实感的增量
    ...
```

适用范围：Python、TypeScript / Vue / CSS / HTML、`.env*`、TOML、YAML、Shell 等所有手写源码与配置。

例外：按行生效的工具指令必须留在行尾，不能移到上一行，例如
`# noqa: ...`、`# type: ignore[...]`、`# pragma: no cover`。

文档（Markdown）代码块中的示例标注不视为源码注释，保持原样即可。

## 验证

提交前跑全量检查：

```bash
uv run python scripts/check_all.py
```
