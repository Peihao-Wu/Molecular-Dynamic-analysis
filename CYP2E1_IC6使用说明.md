# CYP2E1（3LC4）留血红素的自动建系

现有 PDB 提供 HEM 原子位置。对接所用 Meeko 模板记录化学组分。生成 GROMACS 拓扑还需要与蛋白力场兼容的 HEM 和轴向 Cys437 部分电荷、原子类型及键、角、二面角和非键参数。这个可选安装器把已有的 IC6 参数接入项目，安装一次后可重复提交。

## 配位模型

IC6 将 Fe(III) 建模为高自旋五配位。五个配位原子是 HEM 的四个卟啉 N 和 Cys437 的 SG。3LC4 晶体结构包含原抑制剂 LC4，工作流在对接前移除了 LC4。使用 IC6 时也没有指定第六个轴向配体。适用场景是待测化学物以非配位方式结合的探索性模拟。如果研究的是轴向水配位或待测化学物直接配位铁，需要为该状态选用匹配的参数。Vina 位姿与 `selected_poses.csv` 中的 `heme_fe_distance_A` 可用于查看邻近情况，该列是 Fe 与所有配体重原子的最短距离。

参数引用 [Shahrokh 等，J. Comput. Chem. 2012](https://doi.org/10.1002/jcc.21922)。安装器使用 [CYPForge 固定版本的 IC6 文件](https://github.com/ZiyanZhuang/CYPForge/tree/21f73d3b6068a61971c35ecca3ce3d5892d875ad/src/cypforge/data/heme_params/IC6)，并记录三个文件的 SHA-256。晶体结构见 [PDB 3LC4](https://www.rcsb.org/structure/3LC4)。

## 一次性配置

在项目根目录执行。已有固定版本的本地参数文件时，使用 `--from-dir /绝对路径/IC6`。登录节点可访问 GitHub 时也可用 `--download`。

```bash
python3 ./molecular_md_pipeline/install_cyp2e1_ic6.py --from-dir /绝对路径/IC6
```

本地目录应含同一固定版本的 `HEM.mol2`、`CYP.mol2` 和 `IC6.frcmod`。若原始文件名为 `CYP2E1_3LC4.pdb`，同时指定 `--target CYP2E1_3LC4`。安装器会创建 `md_components/<受体>/receptor.leap` 和模型记录。软件沿用现有 `mdprep` 与 GROMACS。配套参数可以完全离线用于 Slurm 作业。

## 补跑现有四组

```bash
MD_TARGET=CYP2E1 \
MD_REUSE_DOCKING_FROM=data4md/md-run-原批次 \
bash ./run_md_one_click.sh
```

调用会在登录节点做输入检查和提交。Slurm 依次处理 LEaP 与 GROMACS 建系、能量最小化、NVT/NPT、生产 MD 和 PDF 报告。新运行目录中只有目标受体的四组，使用旧运行目录里的已选位姿。默认生产 100 ns。先做建系检查时，可在命令前添加 `MD_STAGE=build`。要从原始结构开始提交全部 16 组，则直接运行 `bash ./run_md_one_click.sh`。

每组 `system_summary.csv` 记录 Fe–SG 起始距离、组分、净电荷和最小化状态。脚本从输入保留 HEM 重原子坐标，在 LEaP 中连结轴向 Cys437 和 Fe，并在 AMBER 及转换后的 GROMACS 拓扑核查五条配位键。项目沿用原有的 ff14SB、GAFF2 和 TIP3P 设置。此实现根据蛋白骨架距离保留原有链断点处理，在有缺段的地方建模为链末端。

## 使用已有轨迹重出报告

项目根目录有可执行的 `gmx_MMPBSA_md2_local.sh` 时，报告作业会自动运行 MM/PBSA。把运行路径替换成 CYP2E1 的实际补跑批次即可。

```bash
bash ./run_md_reports.sh data4md/md-run-CYP2E1补跑批次
```

报告优先核查建系时保存的 IC6 快照，再复用对应轨迹的拓扑。MM/PBSA 使用标准 mbondi3 PB 半径。图 6 显示 Fe 的实际半径并把结果标为探索性估算。原始半径审计与 `ic6_pb_model.json` 位于该组合的 `mmpbsa/` 目录。
