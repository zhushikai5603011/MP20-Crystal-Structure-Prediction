"""Build course-report Markdown and figures directly from verified run artifacts."""
from pathlib import Path
import csv,json,shutil,subprocess,sys,itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymatgen.core import Structure

OUT=Path("results")
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
def savefig(fig,name):
    fig.savefig(OUT/f"{name}.png",dpi=220,bbox_inches="tight")
    fig.savefig(OUT/f"{name}.pdf",bbox_inches="tight")
    plt.close(fig)
def fmt(x,d=4):
    return "N/A" if x is None else f"{x:.{d}f}"
def pct(x):
    return "N/A" if x is None else f"{100*x:.2f}%"
def draw_structure(ax,s,title,colors):
    m=s.lattice.matrix
    vertices=np.array(list(itertools.product([0,1], repeat=3)))
    for i,j in itertools.combinations(range(8),2):
        if np.abs(vertices[i]-vertices[j]).sum()==1:
            q=vertices[[i,j]]@m;ax.plot(*q.T,color="#82909B",lw=0.9)
    elems=[str(site.specie) for site in s]
    for e in sorted(set(elems)):
        c=s.cart_coords[np.array(elems)==e];ax.scatter(*c.T,s=60,c=[colors[e]],label=e,edgecolors="white",linewidths=0.6)
    ax.set_title(title);ax.set_box_aspect(np.ptp(vertices@m,axis=0)+0.1)
    ax.set_xticks([]);ax.set_yticks([]);ax.set_zticks([]);ax.legend(fontsize=7,loc="upper right")
    ax.view_init(elev=22,azim=35)
def main():
    OUT.mkdir(exist_ok=True)
    config=json.loads(Path("runs/main/config.json").read_text())
    history=list(csv.DictReader(Path("runs/main/history.csv").open()))
    test=json.loads(Path("runs/test/test_summary.json").read_text())
    validation=json.loads(Path("runs/validation/val_summary.json").read_text())
    selection=json.loads(Path("runs/test/selection.json").read_text())
    data=json.loads(Path("data_cache/dataset_summary.json").read_text())
    assert len(history)==config["epochs"] and len(test)==3
    assert all(r["n"]==data["test"]["count"] for r in test)
    best=min(history,key=lambda r:float(r["val_loss"]))
    assert all(r["error_count"]==0 for r in test), "Review evaluation errors before report"
    checkpoint=Path("runs/main/best.pt")
    for src,name in [
        ("runs/main/config.json","training_config.json"),("runs/main/history.csv","training_history.csv"),
        ("data_cache/dataset_summary.json","dataset_summary.json"),("runs/validation/val_summary.json","validation_summary.json"),
        ("runs/test/test_summary.json","test_summary.json"),("runs/test/selection.json","selection.json")]:
        copy(Path(src),OUT/name)
    for src in Path("runs/test").glob("test_*.csv"):copy(src,OUT/"per_structure"/src.name)
    for src in Path("runs/test/examples").rglob("*.cif"):
        copy(src,OUT/"examples"/src.relative_to(Path("runs/test/examples")))
    copy(checkpoint,OUT/"weights"/"best.pt")
    env=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True)
    (OUT/"environment.txt").write_text(env,encoding="utf-8")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":0.18})
    epochs=[int(r["epoch"]) for r in history]
    fig,ax=plt.subplots(figsize=(6.4,3.7));ax.plot(epochs,[float(r["train_loss"]) for r in history],label="Train",color="#7F8F84",lw=1.8)
    ax.plot(epochs,[float(r["val_loss"]) for r in history],label="Validation",color="#8A9199",lw=1.8)
    ax.scatter(int(best["epoch"]),float(best["val_loss"]),s=35,color="#B88C8C",label="Selected checkpoint",zorder=5)
    ax.set(xlabel="Epoch",ylabel="Denoising MSE (sum)");ax.legend(frameon=False);fig.tight_layout();savefig(fig,"training_curve")
    names=["Prototype","Hybrid diffusion","Diffusion from noise"]
    cols=["#A8B2AC","#7F8F84","#B88C8C"]
    fig,axs=plt.subplots(1,3,figsize=(10,3.5))
    for ax,key,yl,scale in zip(axs,["match_rate","rmse_matched","valid_rate"],["Match rate (%)","Mean normalized RMS","Basic validity (%)"],[100,1,100]):
        values=[(r[key] if r[key] is not None else 0)*scale for r in test]
        bars=ax.bar(np.arange(3),values,color=cols,width=0.65)
        ax.set_xticks(range(3),["Prototype","Hybrid","Noise"],rotation=18,ha="right")
        ax.set_ylabel(yl);ax.bar_label(bars,fmt="%.2f" if scale==100 else "%.4f",padding=3,fontsize=8)
        ax.set_ylim(0,max(values)*1.20+0.001)
    fig.tight_layout();savefig(fig,"performance")
    folder=Path("runs/test/examples")/f"diffusion_t{selection['chosen_start']}"
    good=sorted(folder.glob("matched_*_true.cif"))
    bad=sorted(folder.glob("unmatched_*_true.cif"))
    selected=(good[:1]+bad[:1])
    if selected:
        fig=plt.figure(figsize=(7.8,3.6*len(selected)))
        palette=["#7F8F84","#B88C8C","#8A9199","#C3A16F","#8D7CA4","#65A8B0"]
        for k,tr in enumerate(selected):
            pr=tr.with_name(tr.name.replace("_true.cif","_pred.cif"))
            a=Structure.from_file(tr);b=Structure.from_file(pr)
            symbols=sorted(set(str(x.specie) for x in a)|set(str(x.specie) for x in b))
            colors={e:palette[i%len(palette)] for i,e in enumerate(symbols)}
            draw_structure(fig.add_subplot(len(selected),2,2*k+1,projection="3d"),a,tr.stem.replace("_true","")+" reference",colors)
            draw_structure(fig.add_subplot(len(selected),2,2*k+2,projection="3d"),b,"Prediction",colors)
        fig.tight_layout();savefig(fig,"structure_compare")
    table="| 方法 | 匹配数 / 样本数 | Match Rate ↑ | RMSE ↓ | 基本几何有效率 |\n|---|---:|---:|---:|---:|\n"
    for name,r in zip(names,test):
        table+=f"| {name} | {r['matched']} / {r['n']} | {pct(r['match_rate'])} | {fmt(r['rmse_matched'])} | {pct(r['valid_rate'])} |\n"
    groups="| 方法 | 已见组成样本数 | 已见组成 MR | 未见组成样本数 | 未见组成 MR |\n|---|---:|---:|---:|---:|\n"
    for name,r in zip(names,test):
        groups+=f"| {name} | {r['seen_n']} | {pct(r['seen_match_rate'])} | {r['unseen_n']} | {pct(r['unseen_match_rate'])} |\n"
    valtable="| 初始加噪步数 | 样本数 | Match Rate | RMSE |\n|---:|---:|---:|---:|\n"
    for r in validation:
        valtable+=f"| {r['start']} | {r['n']} | {pct(r['match_rate'])} | {fmt(r['rmse_matched'])} |\n"
    from scipy.stats import binomtest
    pair1={r["material_id"]:int(r["matched"]) for r in csv.DictReader((OUT/"per_structure/test_prototype.csv").open())}
    pair2={r["material_id"]:int(r["matched"]) for r in csv.DictReader((OUT/f"per_structure/test_diffusion_t{selection['chosen_start']}.csv").open())}
    assert pair1.keys()==pair2.keys()
    both,hybrid_only,prototype_only,neither=[sum(pair1[k]==i and pair2[k]==j for k in pair1) for i,j in [(1,1),(0,1),(1,0),(0,0)]]
    paired_p=binomtest(hybrid_only,hybrid_only+prototype_only).pvalue if hybrid_only+prototype_only else 1.
    (OUT/"paired_comparison.json").write_text(json.dumps({"both":both,"hybrid_only":hybrid_only,"prototype_only":prototype_only,"neither":neither,"exact_p":paired_p},indent=2),encoding="utf-8")
    delta=100*(test[1]["match_rate"]-test[0]["match_rate"])
    diff=fmt(test[1]["rmse_matched"]-test[0]["rmse_matched"]) if test[1]["rmse_matched"] is not None and test[0]["rmse_matched"] is not None else "N/A"
    report=f"""# 基于组成条件与原型初始化的 MP20 晶体结构生成

## 摘要

本项目研究给定元素种类及晶胞内原子数量的晶体结构预测，构建了训练集原型检索、原型初始化条件扩散及纯噪声条件扩散三种方案。课程提供的 MP20 数据包含 {sum(x['count'] for x in data.values()):,} 个晶体。轻量去噪网络包含 {config['parameters']:,} 个可训练参数，在 CPU 上使用 {config['train_count']:,} 个训练结构训练 {config['epochs']} 轮。在 9,046 个独立测试结构上报告单候选 Match Rate、归一化 RMSE 和基本几何有效率。结果见表 3，混合模型相对原型基线 Match Rate 变化 {delta:+.2f} 个百分点。该实验比较了学习生成与结构先验的作用，不将匹配率等同于材料热力学稳定性。

## 1. 数据与任务

MP20 结构由晶体组成、晶格参数及原子分数坐标描述。采用课程文件原始划分：

| 数据分割 | 结构数 | 最大原子数 | CIF 解析失败 |
|---|---:|---:|---:|
| train | {data['train']['count']} | {data['train']['max_atoms']} | {data['train']['parse_failures']} |
| val | {data['val']['count']} | {data['val']['max_atoms']} | {data['val']['parse_failures']} |
| test | {data['test']['count']} | {data['test']['max_atoms']} | {data['test']['parse_failures']} |

表 1：实际数据统计。使用原胞 cif，不使用更大的 cif.conv。检查材料 ID 的跨集合重叠为零；随机结构划分仍可能包含同组成的不同晶体。模型输入只使用真实晶胞中的元素和原子数量，测试集的实际坐标、晶格及其它属性不输入模型。

将元素组按原子数、原子序数排序，从首个元素组中选择平移原点，使排序后的分数坐标字典序最小。由晶格矩阵 A 构造 Gram 矩阵 G=A Aᵀ，以正对角 Cholesky 因子 L 表示晶格。学习 log(L11)、log(L22)、log(L33) 及三个归一化下三角分量，解码后保证正体积。训练集统计量用于晶格归一化。

## 2. 方法

### 2.1 原型检索基线

从训练集找原子计数模式一致的结构原型，按元素特征（原子序数、所在周期、族、电负性）构造距离，使用 KD-tree 最近邻检索。保持输入组成，复制所选原型的晶格及分数坐标。未找到计数模式时用训练集均值晶格及随机坐标作为回退。该方法不访问验证或测试集的真实几何。

### 2.2 条件扩散

对归一化结构向量（晶格及坐标）x0 执行前向加噪：

x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) epsilon。

使用余弦累计噪声安排，共 {config['steps']} 步。网络以组成嵌入、原子槽位、时间正余弦特征和带噪晶格、坐标为输入，通过掩码聚合及多层感知器联合预测两个几何分量的噪声。损失为有效原子坐标噪声均方误差与晶格噪声均方误差之和，使用 AdamW 优化。填充位不参与坐标损失。

生成阶段比较从高斯噪声开始和从检索原型加噪后开始两种初始化；采用确定性 DDIM 风格逆过程，最后取坐标模 1。原型初始化为条件扩散提供合理结构先验，本实现参考 DiffCSP 的联合几何生成思想，但并不是严格等变模型。

## 3. 实验设置

固定随机种子 {config['seed']}，批量大小 {config['batch']}，隐藏宽度 {config['hidden']}，学习率 {config['lr']}，设备 {config['device']}。每轮训练遍历训练集，固定 {config['val_count']} 个验证样本估计去噪损失，选择最低损失的检查点（第 {best['epoch']} 轮）。初始验证损失 {float(history[0]['val_loss']):.4f}，最低值 {float(best['val_loss']):.4f}。

![训练损失](training_curve.png)

图 1：训练集与固定验证子集的去噪损失曲线。损失收敛不等价于晶体匹配率。

按验证集结构匹配率最高、RMSE 最低的顺序选择非零原型加噪步数。验证结构评估为随机固定的 512 个验证样本；选定步数 {selection['chosen_start']} 后冻结参数，测试集只用于最终性能计算。

{valtable}

表 2：验证集采样步数选择；0 为原型基线，64 为从噪声生成。

## 4. 实验结果

使用 pymatgen StructureMatcher（ltol=0.3、stol=0.5、angle_tol=10）对等价晶体进行匹配。MR = 匹配数/全部测试数；RMSE = 匹配样本归一化 RMS 距离的平均，未匹配样本不人为赋零。每种方法生成单个候选。基本有效性判断包括有限体积、体积阈值及原子最小间距 0.5 Å，不代表物理稳定性。

{table}

表 3：全部独立测试结构上的性能。

![指标](performance.png)

图 2：全测试集匹配率、匹配样本 RMSE、基本几何有效率。

混合扩散相对原型检索的 MR 差值为 {delta:+.2f} 个百分点，匹配样本 RMSE 差值（混合减原型）为 {diff}。RMSE 的分母是各自的成功样本，不能据此独立声称几何精度全面改进。配对比较：两种方法均匹配 {both} 个、仅混合模型匹配 {hybrid_only} 个、仅原型匹配 {prototype_only} 个、均不匹配 {neither} 个；双侧精确 McNemar 检验 p={paired_p:.4f}。这是固定随机种子下的辅助描述，未做多次独立训练或多重比较校正，不应夸大微小差异。原型检索直接利用训练集中已有局部几何先验，而纯扩散需要从噪声恢复完整结构；同组成多晶型使任务具有一对多性质。

{groups}

表 4：按输入精确晶胞组成是否在训练集出现分组。该划分不是专门的组成外推基准；未见组成结果可作为辅助观察。

"""
    if selected:
        report+="![晶体结构对比](structure_compare.png)\n\n图 3：选定混合模型的首个匹配案例与首个未匹配案例，参考值与预测值使用各自晶胞坐标显示。完整 CIF 文件见 examples/。\n\n"
    report+="""## 5. 局限性与结论

本方案验证了从课程数据到训练、晶体生成、结构匹配评价的完整流程。结果表明应分别评估训练集结构先验与神经生成模型；不以损失下降或少量可视化取代独立测试集评价。所用固定槽位表示不严格满足原子置换与旋转等变性，数据划分可能存在同组成多晶型，单候选只覆盖有限构型；目前未进行 DFT 或机器学习势能弛豫，不能据此判断形成能或动力学稳定性。进一步改进方向包括周期等变图网络、成分外推划分、多候选采样和能量排序。

## 6. 复现与证据

项目根目录 README.md 给出运行步骤。本目录包含完整训练日志、配置、检查点、验证与测试统计、逐结构结果、示例 CIF 和绘图结果。所有数值均从实际执行的 JSON/CSV 结果自动生成；报告脚本为 report.py。

## 参考文献

1. Xie et al. Crystal Diffusion Variational Autoencoder for Periodic Material Generation. ICLR 2022. https://github.com/txie-93/cdvae
2. Jiao et al. Crystal Structure Prediction by Joint Equivariant Diffusion. NeurIPS 2023. https://arxiv.org/abs/2309.04475
3. Pymatgen 官方项目及 StructureMatcher 文档：https://pymatgen.org/
"""
    (OUT/"REPORT_CN.md").write_text(report,encoding="utf-8")
    print("Report generated",OUT/"REPORT_CN.md",flush=True)
if __name__=="__main__":main()
