# 模型文件

模型二进制不纳入 Git 历史。

## 正式演示模型

当前演示使用正式训练第 40 轮的 `best.pt`，通过私有仓库的 [v0.1.0 Release](https://github.com/CanCerLe0/hand_demo/releases/tag/v0.1.0) 分发，需要仓库访问权限。

在项目根目录使用已登录的 GitHub CLI 下载：

```sh
mkdir -p runs/day1/formal/weights
gh release download v0.1.0 --repo CanCerLe0/hand_demo --pattern best.pt --dir runs/day1/formal/weights
shasum -a 256 runs/day1/formal/weights/best.pt
```

预期 SHA-256：`4abcf6c9cf48f57badb0a4a335c7c0828cc6277cc0d49ffb70052aaa4b1b6e79`。

也可登录 GitHub 后从 Release 页面下载，将文件放到上述路径。已有模型时无需重复下载。安装 Python 依赖并放置正式模型后，即可运行实时摄像头；数据集仅在训练、自检或图片演示时需要。

## 官方预训练模型

环境自检和重新训练需要 `weights/yolo26n-pose.pt`，请从 [Ultralytics 发布地址](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt) 下载并放到该路径。

预期 SHA-256：`eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9`。

官方预训练模型与本项目五个穴位的正式演示模型用途不同，不能互相替代。
