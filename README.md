# Molecular Dynamic analysis

本项目使用 Meeko 和 AutoDock Vina 进行受体准备与盲对接，使用 AmberTools、ParmEd 和 GROMACS 建系并运行分子动力学。每个蛋白–配体组合输出六张分析图和一份六页 PDF。

在集群上，**已有 PDB、SDF、组分模板和力场参数时，输入准备、对接、建系、生产模拟及报告可在不访问外网的情况下完成**。陌生蛋白的结构检查与 Slurm 提交分别运行。

## 1. 文件放在哪里

从 GitHub 克隆后，在仓库根目录准备自己的 `data/` 输入。已经在集群上用压缩包运行的项目，可以在原目录更新。更新前先备份自己改过的 `receptor_components.json` 和启动脚本。

```bash
git clone https://github.com/Peihao-Wu/Molecular-Dynamic-analysis.git
cd Molecular-Dynamic-analysis
mkdir -p data/protein data/compouds
```

| 文件或目录 | 用途 |
|---|---|
| `data/protein/*.pdb` | 待分析的受体。使用保留所需金属、辅因子等组分的完整 PDB |
| `data/compouds/*.sdf` | 待测配体，每个 SDF 一种化合物。也支持 `data/compounds/`，两个目录中只能有一个存放 SDF |
| `receptor_components.json` | 每个受体的目标链、组分保留和移除规则 |
| `vina_templates/` | Meeko 使用的额外组分模板。包内提供 HEM 模板 |
| `md_components/<受体名>/` | 保留组分所需的 MD 参数和 `receptor.leap` |
| `prepared_md_inputs/` | 登录节点脚本的默认暂存目录，可通过 `--out` 改名 |
| `data4md/md-run-*/` | 每次 Slurm 提交独立保存的配置、作业号、日志和结果 |

`<受体名>` 是 PDB 文件名去掉 `.pdb` 后的部分。例如，`NEWPROT.pdb` 的受体名是 `NEWPROT`，`CYP2E1_3LC4.pdb` 的受体名是 `CYP2E1_3LC4`。文件名使用字母、数字、下划线、短横线或点。

输入准备脚本使用 Python 3.8 或更新版本。提交和计算阶段使用项目已有的 `mdprep`、GROMACS 和 Slurm。若 Conda 或 GROMACS 装在不同位置，可用 `MD_ENV_PREFIX`、`CONDA_EXE` 和 `MD_GMXRC` 指定路径。CPU 和 GPU 也可分别设定 `MD_GMX_CPU_RC` 和 `MD_GMX_GPU_RC`。

## 2. 在登录节点离线准备陌生蛋白

### 2.1 检查本地 PDB 和目标链

使用从本地目录、共享盘或已上传的文件取得的 PDB。PDB 中已有 HEM、FAD 或金属坐标时，应使用同一份完整结构来保留它们与蛋白的实验相对位置。

```bash
# 检查 data/protein 中已经放好的结构
bash ./prepare_md_inputs.sh \
  --local-pdb data/protein/NEWPROT.pdb \
  --offline --out prepared_md_inputs

# 检查一个尚未加入项目的新受体，并指定 A 链
# 将 /共享路径/NEWPROT.pdb 替换为实际路径
bash ./prepare_md_inputs.sh \
  --local-pdb /共享路径/NEWPROT.pdb \
  --chain A --offline --out prepared_newprot
```

两条命令分别演示不同输入场景，选一种即可。`--local-pdb` 可一次接收多个文件。`--chain` 只用于单个受体，空链写 `_`。省略时，脚本优先用当前配置中的链，或根据 PDB 记录自动选一条蛋白链。蛋白复合物应核对所选链，尤其是结合位点位于多链界面时。

### 2.2 读暂存结果

| 文件 | 怎样使用 |
|---|---|
| `protein/NEWPROT.pdb` | PDB 含原始坐标。确认后可复制到 `data/protein/` |
| `receptor_components.csv` | 看 `selected_chain`、`component`、`chain`、`residue`、`linked_atoms`、`action` 和 `reason` |
| `input_files.csv` | 核对文件来源、缓存状态和失败原因 |
| `ccd/*.cif` | 已有的组分化学定义。离线时，缺失的 CCD 在组分表中标为 `skipped_offline` |

`review` 表示需要确定组分如何处理。`outside_chain` 表示组分位于默认选定蛋白链以外。此时应判断研究对象是否需要该组分或其所在链。普通晶体水默认移除，后续建系会补加溶剂。参与配位或关键相互作用的水应按具体位点决定是否保留。

已有待测小分子 SDF 时，可以直接放到项目当前使用的配体目录。脚本可以用已有二维 SDF 生成三维构象，输入应含一个化合物，并核查立体化学与是否混有盐或多个分子。

```bash
# 仅当所需文件尚在暂存目录或共享目录时复制
cp -n prepared_newprot/protein/NEWPROT.pdb data/protein/
cp -n /共享路径/Compound01.sdf data/compouds/
```

如果项目用的是 `data/compounds/`，把第二条命令的目的目录改成它。已有文件可以直接使用。`cp -n` 会保留项目中已有的同名文件。

### 2.3 离线复用按编号命名的缓存

若共享盘已经提供按编号导出的结构和化学物，先按脚本约定把文件放进同一个 `--out` 目录，再用 `--offline` 按编号检查。

| `--out` 下的文件 | 对应参数 |
|---|---|
| `protein/1HCK.pdb` | `--pdb 1HCK` |
| `compouds/CID_634081.sdf` | `--cid 634081` |
| `ccd/ATP.cif` | 脚本发现 ATP 时读取 |

```bash
bash ./prepare_md_inputs.sh \
  --pdb 1HCK --cid 634081 --offline --out prepared_md_inputs
```

离线模式缺少所指定的 PDB 或 SDF 时，会在 `input_files.csv` 记录 `failed`。此时从已有本地或共享数据补齐文件，再执行同一命令。省略 `--offline` 时，缺少缓存的 PDB、CCD 和 CID 数据由脚本分别向公共 RCSB 或 PubChem 服务请求。登录节点离线作业使用上面的本地文件或缓存方式。

## 3. 为新受体确认组分规则

先确定模拟的是哪个状态，例如含金属的酶、去除共晶配体后的受体，或必须与其他链一起建模的复合物。常规蛋白残基由脚本识别。待替换的共晶配体通常移除。活性或结构需要的金属、辅因子和修饰按研究状态处理。当前流程默认只建一条受体蛋白链。膜、核酸参与的体系和多链结合界面需要单独建模。

将新受体条目添加到现有 `receptor_components.json` 的 `receptors` 对象中，保留其中已有条目。下面是示例，`L01:A:301` 和 `ZN:A:302` 要替换成组分表中的实际值，或删除不适用的规则。

```json
{
  "NEWPROT": {
    "chain": "A",
    "remove": {
      "L01:A:301": "Remove the co-crystallized ligand before docking the test compound."
    },
    "keep": {
      "ZN:A:302": "Retain the catalytic zinc in the modeled receptor."
    }
  }
}
```

`--chain A` 只控制本次登录节点检查。后续 Slurm 作业使用 `receptor_components.json` 的 `chain` 字段，因此需要在规则中写入最终选定的链。脂质、金属和其他辅因子的 `.cif` 是**化学定义**。保留组分进入对接时需要 Meeko 自带或本地模板，进入 MD 时还需要适用的力场参数与 `md_components/NEWPROT/receptor.leap`。

### CYP2E1 的 HEM 与 IC6

3LC4 的完整 PDB 中已有 HEM 坐标，包内也已有 HEM 的对接模板。做 MD 时，可继续使用已配置好的 `md_components/<受体名>/`。若要从本地安装 IC6 五配位参数，将安装器支持的固定版本 `HEM.mol2`、`CYP.mol2` 和 `IC6.frcmod` 放在同一个本地目录。安装器会核对三个文件的 SHA-256。

```bash
# 对应 data/protein/CYP2E1.pdb
python3 ./molecular_md_pipeline/install_cyp2e1_ic6.py \
  --from-dir /共享路径/IC6 --target CYP2E1

# 若受体文件名为 CYP2E1_3LC4.pdb，则用以下命令代替
python3 ./molecular_md_pipeline/install_cyp2e1_ic6.py \
  --from-dir /共享路径/IC6 --target CYP2E1_3LC4
```

IC6 适用于这里定义的 Fe(III) 五配位模型。若研究待测配体直接配位铁或轴向水配位，应选用匹配的物理模型。详见 [CYP2E1 IC6 使用说明](CYP2E1_IC6使用说明.md)。

## 4. 用 Slurm 提交对接和 MD

### 4.1 检查配置并试跑陌生受体

```bash
# 检查新受体的输入和对接环境，不提交计算作业
bash ./run_md_workflow.sh --check --stage dock --target NEWPROT

# 先对接并导出位姿，检查选择的链、组分以及结合位置
env -u MD_REUSE_DOCKING_FROM MD_TARGET=NEWPROT MD_STAGE=dock \
  bash ./run_md_one_click.sh

# 用该次对接的位姿继续建系、生产模拟和报告
# 把 md-run-实际目录名 换成上一步打印的 Run 目录
MD_TARGET=NEWPROT MD_STAGE=full \
  MD_REUSE_DOCKING_FROM=data4md/md-run-实际目录名 \
  bash ./run_md_one_click.sh 100
```

启动检查即使打印 `Input check passed`，仍应查看上方的 `review` 或错误信息。先完成对接再复用选定位姿时，应核对 `poses/selected_poses.csv` 里包含要运行的组合。

### 4.2 从当前项目的 PDB 和 SDF 重新开始

```bash
# 提交 data 中的全部蛋白 × 配体组合，每组 100 ns
env -u MD_REUSE_DOCKING_FROM -u MD_TARGET -u MD_STAGE \
  MD_SEED=42 VINA_SEED=42 MD_REPLICATE=1 \
  bash ./run_md_one_click.sh 100

# 仅提交 NEWPROT 对应的组合，每组 20 ns 做短测试
env -u MD_REUSE_DOCKING_FROM MD_TARGET=NEWPROT MD_STAGE=full \
  bash ./run_md_one_click.sh 20
```

| 项目 | 一键脚本的默认值 |
|---|---|
| Vina | `exhaustiveness=1024`，最多 40 个位姿，评分窗口 8 kcal/mol，盲对接盒每侧外扩 12 Å |
| 准备作业 | 64 CPU，每次 Vina 对接用 16 CPU |
| 建系 | ff14SB、GAFF2/AM1-BCC、TIP3P，约 0.15 M NaCl，加反离子中和 |
| GROMACS | EM 最多 100000 步，NVT 500 ps，NPT 1000 ps，生产 100 ns，2 fs 步长，每 10 ps 输出轨迹 |
| 生产作业 | `NV4090`，每组 1 GPU、8 CPU，数组并行上限 8 组 |
| 报告 | 一键提交使用 8 个分析进程，单独提交报告默认 2 个 |

默认种子为 42。用 `MD_NS` 或位置参数改变生产时长，用 `VINA_EXHAUSTIVENESS` 修改搜索强度，用 `MD_PARALLEL` 改变生产数组并行上限。并行上限表示可同时运行的任务数，集群的提交配额由站点的 Slurm 规则决定。

## 5. 用旧轨迹单独重出报告

必须传入对应批次的 `md-run-*` 目录，目录内有 `config.json`。项目自己的生产轨迹还需有 `md_complete.json` 来标明已完成。运行时将下例的批次名替换为实际目录。

```bash
# 原批次
bash ./run_md_reports.sh data4md/md-run-原批次

# CYP2E1 补跑批次
bash ./run_md_reports.sh data4md/md-run-CYP2E1补跑批次
```

脚本从旧批次读取选定的对接位姿、拓扑和轨迹，报告写入命令打印的新 `Run` 目录。在其 `visualization-<报告作业ID>/pdf/` 下查看每组的六页 PDF。

| 页码 | 内容 |
|---|---|
| 1 | RMSD、RMSF、回转半径、氢键数、SASA、三维自由能景观 |
| 2 | 所选 Vina 位姿的结合口袋、评分和接触距离 |
| 3 | MD 代表帧的二维相互作用 |
| 4 | DSSP、DCCM、PCA、Ramachandran |
| 5 | 蛋白–配体氢键时间线 |
| 6 | MM/PBSA 分项能量与残基分解 |

完整流程和报告流程会自动查找可执行的 MM/PBSA 程序，按顺序查找项目根目录、同一用户的 `~/workdir/md2/gmx_MMPBSA_md2_local.sh`、选定 Conda 环境和 `PATH`。也可用 `MD_MMPBSA_BIN` 指定可执行路径。提交时的 `[MM/PBSA]` 行会显示选中的程序或缺失原因。缺少程序、完整轨迹或计算失败时，图 6 和 `figure_manifest.csv` 会记录原因。完整参数见 [高级报告使用说明](高级报告_使用说明.md)。

## 6. 运行状态和常见问题

| 现象 | 先检查哪里 |
|---|---|
| 新受体的 PDB 或 SDF 没读到 | `input_files.csv`。确认 `--out` 目录、文件名和 `--offline` 缓存路径 |
| 对接准备提示 `Unreviewed receptor components` | `receptor_components.csv` 或 `vina/receptor_components.csv`。核对目标链与残基编号，再完善 `receptor_components.json` |
| `awaiting_component_parameters` | `systems/system_summary.csv` 的 `message`。核对 `md_components/<受体名>/receptor.leap` 和配套参数 |
| `AssocGrpSubmitJobsLimit` | `jobs.json` 和 `squeue -u "$USER"`。核对哪些阶段已经提交，以及团队仍占用多少提交名额 |
| GROMACS 缺少 `GLIBCXX` 或 `CXXABI` | 对应 `logs/gmx_prepare.log` 或 `logs/gmx_production_<组合名>.log`。可用 `gmx_check.slurm` 验证计算节点的模块与 GROMACS 路径 |
| 生产作业到时限结束 | `sacct` 和各组合的 GROMACS 日志。确认旧作业已全部结束，再使用 `--resume` 复用原配置和检查点 |
| PDF 某页为空或 MM/PBSA 缺失 | 对应报告的 `workflow_audit.csv` 和 `figure_manifest.csv`，再查具体日志 |

```bash
# 把示例编号和目录替换为本次提交输出
sacct -j 123456 --format=JobID,JobName,State,ExitCode,Elapsed
bash ./run_md_workflow.sh --resume data4md/md-run-实际目录名
```

需要复核组分处理原理时，见 [非标准组分建模说明](非标准组分建模说明.md)。
