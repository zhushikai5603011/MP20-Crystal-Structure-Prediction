# MP20 Crystal Structure Prediction / 晶体结构生成

课程考核的可复现项目。输入晶胞内的元素种类及各元素的**实际原子个数**（1–20 个），生成晶格矩阵与分数坐标并输出 CIF。输入不含真实晶格、空间群或真实原子坐标。

## 方法
1. **Prototype**：按元素计数的排序元组检索训练集中的同计量结构。以原子序数、周期、族和电负性为元素特征，通过 KD-tree 找最邻近的训练原型，再替换为输入的元素种类。
2. **Prototype-conditioned diffusion**：轻量 PyTorch 条件加噪/去噪网络。使用同计量原型作初始化，在几何空间中进行有限步 DDIM 风格采样。
3. **Diffusion from noise**：用相同网络从高斯噪声初始化，单独衡量神经网络的生成能力。

本项目为独立的轻量实现，参考 DiffCSP 的晶格及分数坐标联合生成思想；不是其等变网络的原版复现，不声称达到论文性能。模型以原子分组、原点规范化、Gram 矩阵 Cholesky 参数等减少坐标表示的不确定性，但不具备严格 E(3) 等变性。

## 环境

Python 3.11；CPU 即可。Windows PowerShell 示例：

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install numpy scipy pymatgen matplotlib
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

可用 Linux/macOS 的等价激活命令。测试版本见 results/environment.txt。CUDA 用户可按 PyTorch 官方说明安装适合自己的版本。

## 数据

使用课程提供的 MP20 train.csv、val.csv、test.csv，三份数据分别 27,136、9,047、9,046 条。将数据目录放在任意位置，传入 --data 参数。使用原胞 cif，不使用 cif.conv（常规晶胞可超过 20 原子）。原始文件不在仓库中分发；公开基准可在 [CDVAE](https://github.com/txie-93/cdvae/tree/main/data/mp_20) 或 [DiffCSP](https://github.com/jiaor17/DiffCSP/tree/main/data/mp_20) 查阅。不同发行版行数或列可能略有区别，本报告以课程提供文件为准。

## 运行

    python -B prepare.py --data "PATH_TO_MP20" --out data_cache
    python -B -m unittest test_core.py -v
    python -B train.py --epochs 2 --train-limit 1024 --val-limit 128 --batch 128 --out runs/smoke
    python -B train.py --epochs 80 --batch 256 --threads 4 --val-limit 2048 --out runs/main
    python -B evaluate.py --checkpoint runs/main/best.pt --split val --limit 512 --starts 0 1 2 4 8 64 --out runs/validation
    python -B final_test.py
    python -B report.py
    # Optional PDF export with a local Chinese TrueType font
    python -m pip install reportlab
    python -B pdf_export.py

训练集只用于训练和模板索引；验证集用于检查点及采样步数选择；测试集只用于最终评价。80 轮训练中每一轮验证损失使用固定随机种子的 2,048 个验证样本，结构验证使用固定 512 个验证样本。最终测试使用全部测试数据，每种方法每个输入只生成一个结构。

从任意给定晶胞组成预测：

    python -B predict.py --formula Na2Cl2 --checkpoint runs/main/best.pt --start 1 --out predicted.cif

这里 Na2Cl2 明确表示晶胞含 2 个 Na 和 2 个 Cl。公式的约分与否可能影响生成晶胞。可指定 --start 0 仅用原型，--start 64 从噪声生成；最终验证选择的步数见结果报告。

## 项目结构

- prepare.py：CIF 预处理、坐标规范化和晶格编码。
- prototype.py：训练集原型检索。
- model.py、train.py：条件去噪模型与训练。
- predict.py：单个组成预测及 CIF 输出。
- evaluate.py、final_test.py：结构匹配评估及验证选参。
- report.py：整理结果、生成图表与报告。
- test_core.py：核心测试。
- [中文报告 PDF](results/REPORT_CN.pdf) 与 [Markdown 版](results/REPORT_CN.md)。
- results/：已完成实验的环境、曲线、指标、示例 CIF 和分析报告。

## 指标

pymatgen StructureMatcher，ltol=0.3、stol=0.5、angle_tol=10。Match Rate = 匹配结构数 / 全部测试样本数；RMSE 为匹配样本的归一化 RMS 距离的平均值，不将未匹配结构当零。Validity 对有限体积及最小原子间距 0.5 Å 作基本几何检查，并不代表热力学稳定性。测试报告另列训练集中已出现/未出现的精确晶胞组成，防止对随机划分泛化能力作过强解读。

## 参考

- Xie et al., Crystal Diffusion Variational Autoencoder for Periodic Material Generation, ICLR 2022. https://github.com/txie-93/cdvae
- Jiao et al., Crystal Structure Prediction by Joint Equivariant Diffusion, NeurIPS 2023. https://arxiv.org/abs/2309.04475
- Ong et al., Python Materials Genomics (pymatgen), Computational Materials Science 68, 314–319 (2013). https://pymatgen.org/
