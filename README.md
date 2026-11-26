# ReviewInsight

ReviewInsight 分析中文商品评论的整评情感、片段主题和商品类别，并提供批量分析和统计结果。 [打开使用虚构评论的静态预览](https://lijoin31-cloud.github.io/reviewinsight-preview/)

## 项目代码

- web/ 包含本地 Python 服务、分析逻辑和前端资源。
- src/reviewinsight/ 包含 TF-IDF、RoBERTa 和属性规则。
- scripts/ 和 experiments/ 包含数据准备、训练、核验与统计复现脚本。

## 本地运行

原项目使用 Python 3.13、CUDA 13.2 版 PyTorch 和 requirements.txt 中的依赖。片段情感及 RoBERTa 推断需要支持原生 BF16 的 CUDA GPU。

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.13.0
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

进行模型推断前，先从项目私有备份取得模型，并放在以下位置。

- experiments/sentiment/tfidf_baseline/model.joblib
- experiments/sentiment/roberta_base/model/ 下的 model.safetensors、config.json、tokenizer.json 和 tokenizer_config.json

在项目根目录启动服务。

```powershell
& .\.venv\Scripts\python.exe -B -X utf8 .\web\server.py
```

启动后可打开本机页面。 [本机智能识别](http://127.0.0.1:8765/#recognition) · [使用说明](web/README.md)
