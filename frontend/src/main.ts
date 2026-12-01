import { createApp } from 'vue'
import 'ant-design-vue/dist/reset.css'
import './style.css'
import App from './App.vue'

// 只注册需要的 ant-design-vue 组件：
// 整包 `app.use(Antd)` 会把全部 ~70 个组件打进主包，体积多出 1MB+。
createApp(App).mount('#app')
