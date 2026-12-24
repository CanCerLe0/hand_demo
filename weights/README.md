# 模型文件

模型二进制不纳入 Git 历史。

## 正式演示模型

当前演示使用正式训练第 40 轮的 `best.pt`，保存在原开发机器的 `runs/day1/formal/weights/best.pt`。该文件约 29 MB，本次未上传，仓库尚无正式模型下载附件。

在其他机器运行时，需要先从原开发机器复制该文件到相同的项目相对路径，再核对哈希：

```sh
shasum -a 256 runs/day1/formal/weights/best.pt
```

预期 SHA-256：`4abcf6c9cf48f57badb0a4a335c7c0828cc6277cc0d49ffb70052aaa4b1b6e79`。

原开发机器已有模型，无需重新准备。安装 Python 依赖并放置正式模型后，即可运行实时摄像头；数据集仅在训练、自检或图片演示时需要。没有这份模型时，可按[数据准备说明](../data/README.md)重新训练，并通过 `scripts/demo.py --weights 路径` 使用新模型。

## 官方预训练模型

环境自检和重新训练需要 `weights/yolo26n-pose.pt`，请从 [Ultralytics 发布地址](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt) 下载并放到该路径。

预期 SHA-256：`eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9`。

官方预训练模型与本项目五个穴位的正式演示模型用途不同，不能互相替代。
