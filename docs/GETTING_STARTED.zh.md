# 快速入门

本指南适用于 PyPI 上的 XScientist `0.1.7`，需要 Python 3.10+ 和 Git。
可先查看 [0.1.7 新特性](README.zh.md#release-017)。

## 升级已有安装

如果此前已安装 XScientist，请在原来的 Python 环境中运行以下命令。

```bash
python -m pip install --upgrade "xscientist==0.1.7"
xscientist --version
```

确认输出为 `0.1.7`。要查看已有研究的进度，运行 `xscientist status ./my-study --lang zh`，
将 `./my-study` 换成原工作区路径。

## 1. 安装、保存想法、查看下一步

首次使用时，无需配置模型、API Key 或 Docker。

```bash
python -m pip install "xscientist==0.1.7"
xscientist explore ./my-study --lang zh
xscientist status ./my-study --lang zh
```

`explore` 会询问预期现象、什么结果会让你改变看法，以及第一个公平检验。只回答你
真正知道的内容即可。`status` 随后只显示当前优先级最高的下一步，不会编造证据或结论。

也可以先运行内置示例，无需连接模型服务。

```bash
xscientist demo ./first-study --autopilot --lang zh
xscientist status ./first-study --lang zh
```

示例成本为 `$0.00`。留出集结果与最初的结论有冲突，因此示例会停在“仍需补充证据”，
并保留两组结果以供复核。

## 2. 按需加入模型

以下示例安装科研运行时和 OpenAI 客户端。使用其他服务时，请选择对应的可选依赖。

```bash
python -m pip install "xscientist[research,openai]==0.1.7"
export OPENAI_API_KEY="..."
xscientist start ./my-study --prepare-only
```

`explore` 已保存的问题会被复用。`--prepare-only` 只创建或更新工作区并检查本地前置
条件，不会启动研究。先按输出修复阻断项，再继续。

工作区就绪后，设置预算并启动。

```bash
xscientist start ./my-study --max-cost-usd 10
xscientist status ./my-study --lang zh
```

本地 Ollama 不需要托管 Key，但生成实验代码仍需配置好的隔离执行器。Provider 可用
不等于科研结论已经通过验证。

## 3. 投稿导向流程

先检查工作区，再设置预算并启动投稿导向流程。

```bash
xscientist start ./my-study --prepare-only
xscientist start ./my-study --autopilot publication --max-cost-usd 10
xscientist status ./my-study --lang zh
```

Publication autopilot 会组织科研、写作和评审门禁，但不承诺完成论文、科学验证、
实际投稿或被任何会议、期刊录用。

## 4. 搜索来源并检查视频证据

请使用已初始化的[研究仓库](LOCAL_RESEARCH_GIT.md#start-a-standalone-research-repository)，
将 `./my-study` 换成仓库路径。配置好[搜索服务](WEB_SEARCH.md)后，
可运行以下命令，最多返回 20 条结果。

```bash
xscientist research web search "干预 X 的视频证据" \
  --vertical video --provider auto --limit 20 --repo ./my-study
```

搜索结果仅提供线索。处理本地视频时，先导入文件，再将 `rso-SOURCE_ID` 换成
`video add` 返回的来源 ID，按实际观察填写 `--result`。

```bash
xscientist research video add ./input.mp4 --repo ./my-study --title "Run A"
xscientist research video observe --repo ./my-study \
  --asset rso-SOURCE_ID --start 1 --end 3 \
  --result "目标物运动发生变化" --max-frames 4
```

导入和抽帧需要 FFmpeg 和 ffprobe。原始媒体单独保存在内容寻址存储中。搜索服务配置、
时间文本检索、VLM 检查预算和隐私边界见[可审计网页搜索](WEB_SEARCH.md)与
[视频资产与证据](VIDEO_EVIDENCE.md)。

## 需要时再继续

- [查看、取消或恢复长任务](LONG_RUNNING_GUIDE.md)
- [保存、比较与恢复 Research Git 检查点](LOCAL_RESEARCH_GIT.md)
- [追溯证据来源与安排独立评审](RESEARCH_INTEGRITY.md)
- [配置模型服务、执行器和专业能力](CONFIG_REFERENCE.md)

上面的命令适用于 `0.1.7`。如需试用该版本发布后的改动，可在独立 Python 环境中
安装**开发版 main**。

```bash
python -m pip install \
  "xscientist @ git+https://github.com/smileformylove/XScientist.git@main"
```

需要复现时，请将 `main` 替换为验证过的完整提交哈希。
