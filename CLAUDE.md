# Claude Code 项目配置

## 项目结构

```
.
├── .claude/           # Claude Code 配置
│   ├── settings.json              # 基础设置（上传）
│   └── settings.local.json        # 本地覆盖（不上传）
├── .vscode/          # VS Code 配置
│   ├── settings.json              # 编辑器设置（上传）
│   └── tasks.json                 # 任务配置（上传）
├── .gitignore        # git 忽略配置
└── README.md         # 项目说明
```

## 配置说明

### .claude/settings.json
- MCP 服务器配置
- 包含: MiniMax, context7, sequential-thinking, github, firecrawl

### .claude/settings.local.json（不上传）
- 本地环境变量
- 权限配置
- 包含 API keys 等敏感信息

### .vscode/settings.json
- 编辑器通用设置
- 文件关联、格式化、缩进等

### .vscode/tasks.json
- 常用任务快捷方式
- Python/Node 运行、Git 操作等

## Git 上传规则

**不上传**:
- `.vscode/settings.local.json`
- `.claude/settings.local.json`
- `.claude/.mcp.json`
- `.claude/scheduled_tasks.lock`
- `skills-lock.json`

**上传**:
- `.claude/settings.json`
- `.vscode/settings.json`
- `.vscode/tasks.json`
- `.gitignore`
