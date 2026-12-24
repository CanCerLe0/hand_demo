# 数据准备

原始数据来自 [hand_acupuncture_points_dataset](https://github.com/fly199123/hand_acupuncture_points_dataset)。本机使用的上游提交为 `1578201844e8899c5514ffd849c48f75f7bd3e50`。图像与标注不重复提交到本仓库。

在项目根目录准备数据（已有 `data/source` 时无需重新克隆）：

```sh
git clone https://github.com/fly199123/hand_acupuncture_points_dataset.git data/source
git -C data/source checkout 1578201844e8899c5514ffd849c48f75f7bd3e50
```

如克隆后图像是 Git LFS 指针文件，请安装 Git LFS 后在 `data/source` 中运行 `git lfs pull`。

`data/source` 需要包含 `dorsum_coco` 与 `palm_coco` 两个目录；每个目录包含 `images/`、`train_coco.json`、`val_coco.json`。数据来源说明保留在下载后的 `data/source/README.md` 中，使用与再分发请遵循上游要求。

安装根目录 README 中的依赖后，转换标注：

```sh
.venv/bin/python scripts/prepare_pose.py
```

脚本生成 `data/pose/hand.yaml`、YOLO 标签、指向本机原图的符号链接及 `runs/day1/labels/` 抽查图。配置和链接包含当前机器的路径，应在每台机器重新生成，不提交 Git。

下载 [预训练权重](../weights/README.md) 后，可在 Apple Silicon 上进行环境检查及训练：

```sh
.venv/bin/python scripts/check_env.py
.venv/bin/python scripts/train_pose.py trial
.venv/bin/python scripts/train_pose.py formal
```

训练输出保存在 `runs/day1/`。重新训练的文件不保证与原开发机器的正式演示权重具有相同哈希；`demo.command` 校验的是原演示版本。使用自行训练的模型时可通过 `scripts/demo.py --weights 路径` 启动。
