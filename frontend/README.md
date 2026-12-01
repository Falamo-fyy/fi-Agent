# fiAgent Web 前端

Vue 3 + Vite + TypeScript，UI 完全由官方组件构成：

- `ant-design-x-vue@2`：`XProvider`、`Conversations`、`Bubble.List`、`Sender`、`Actions`、`ThoughtChain`（单链多节点连线）+ `Think`（节点内推理折叠块）+ `ThoughtChain.Item`（工具调用药丸）
- `@ant-design-x-vue/x-markdown@2`：`XMarkdown`（助手正文渲染）
- `ant-design-vue@4`：`Typography`、`Card`、`Flex`、`Button`、`Tag`、`Alert` 等基础控件

版式对齐官方 ultramodern 样板（280px 会话侧栏 + 居中空态标题 + borderless 气泡 + 圆角 Sender）。

## 注意

`ant-design-vue` **按需引入**：`main.ts` 不要 `app.use(Antd)` 整包注册，
否则全部 ~70 个组件会打进主包（2.31 MB → 1.36 MB）。
需要哪个组件就在用它的文件里 `import { Button } from 'ant-design-vue'`。

主包当前约 1.44 MB / gzip 419 KB；`XMarkdown` 的 Mermaid / KaTeX 是懒加载 chunk，
不进首屏。

```bash
npm install
npm run dev     # http://localhost:5173，/api 代理到 127.0.0.1:8000
npm run build   # 产物在 dist/，由后端 scripts/run_web.py 托管
```

完整架构、接口与启动方式见仓库根目录的 [`docs/web.md`](../docs/web.md)。
