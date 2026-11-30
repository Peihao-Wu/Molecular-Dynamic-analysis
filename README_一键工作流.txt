完整操作流程及登录节点离线准备见《README.md》。
高级报告和复用旧轨迹入口见《高级报告_使用说明.md》。

化学物–蛋白模拟一键工作流

一、运行方式

将 molecular_md_full_workflow_advanced_reports.zip 上传到服务器项目根目录。保留现有
data/protein、data/compouds（也支持 data/compounds）、data4md 和 mdprep 环境。

  cd ~/workdir/molecular_dynamics
  unzip -o molecular_md_full_workflow_advanced_reports.zip
  conda activate mdprep

从 data 下的原始 PDB 和 SDF 开始，使用一键启动脚本：
  bash ./run_md_one_click.sh
它自动检查输入和环境，检查通过即提交 Slurm 准备、生产和报告任务。
默认 Vina exhaustiveness=1024，最多保留 40 个位姿，能量窗口为 8 kcal/mol。
盲对接盒包围所选受体链及保留组分，每侧外扩 12 Å。
准备作业默认申请一个节点的 64 个 CPU，每组 Vina 用 16 个 CPU，最多同时对接 4 组。
生产数组默认最多并行 8 组，每组分配 1 张 NV4090 和 8 个 CPU。
一键流程的报告作业默认使用 8 个 CPU。实际分配由 Slurm 和账户配额决定。
GROMACS 默认 EM 最多 100000 步、NVT 500 ps、NPT 1000 ps、
每组生产 100 ns、每 10 ps 写一帧轨迹。无参数运行会提交这套完整配置。
Vina、GROMACS 和 Slurm 的常用参数集中在 run_md_one_click.sh 中，也可临时覆盖：
  VINA_EXHAUSTIVENESS=2048 MD_NVT_PS=1000 MD_TRAJECTORY_PS=5 \
    bash ./run_md_one_click.sh 60
这会提交 60 ns 生产模拟。短时间运行可指定 `bash ./run_md_one_click.sh 1`。
`run_md_workflow.sh --help` 列出可直接使用的工作流参数。
本轮参数记录在 data4md/md-run-随机ID/config.json，实际使用的 MDP 也逐配对保留。

先查目录、文件列表和环境：
  bash ./run_md_workflow.sh --check --vina-dir vina_prepared_originals \
      --poses-dir data4md/poses-实际作业ID

使用已有的 Vina 与位姿结果，提交建系、能量最小化、NVT、NPT、生产模拟和 PDF：
  bash ./run_md_workflow.sh --vina-dir vina_prepared_originals \
      --poses-dir data4md/poses-实际作业ID --gpu --ns 40

有完整的建系和最小化结果时，加 --systems-dir data4md/systems-实际作业ID。
指定的位姿、对接、建系目录应来自同一批输入。
需要从原始 PDB 和 SDF 开始时，省略以上三个目录参数。
可以先用 --ns 1 做流程试跑。没有 GPU 配额时省略 --gpu，生产任务使用 CPU。
GPU 默认 NV4090，支持 --md-partition NVL40 / NVH100 等。
如集群要求指定 GPU 型号，可以设 --gres gpu:NVIDIAGeForceRTX4090:1。
如需要编译环境模块，从登录节点设：
  export MD_GMX_MODULES='gcc/12.4.0 cuda/12.4.1'

只运行到建系、能量最小化和对接 PDF：--stage build。
使用已有生产轨迹只生成报告：
  bash ./run_md_workflow.sh --stage report --vina-dir vina_prepared_originals \
      --poses-dir data4md/poses-实际作业ID --systems-dir data4md/systems-实际作业ID \
      --production-dir data4md/production-实际作业ID
  外部轨迹按 <production-dir>/<配对名>/md.tpr 和 md.xtc 或 md.trr 保存。
  可选 md.edr 用于温度、压力、密度、势能图。轨迹包含全体系，且与 TPR 原子顺序一致，
  配体使用 LIG 残基名。外部轨迹的模拟完成状态由提供者核对。

继续一次被时限打断的生产任务，在该轮 Slurm 作业退出后：
  bash ./run_md_workflow.sh --resume data4md/md-run-实际目录名
此命令复用原参数、原系统目录和已有 GROMACS 检查点。处于建系/EM 阶段的失败
使用新的工作流提交并复用有效 Vina/位姿。生产时限可在初次提交或续跑时通过 --md-time 调整。
要修改模拟时长、参数或输入，应创建新的运行目录。

二、依赖与参数

各计算阶段由一个入口提交三个可追踪的 Slurm 作业：CPU 准备、生产任务数组、
CPU 报告。生产数组在准备结束后按配对状态启动，报告在数组结束后运行。
脚本使用现有 mdprep。若 --check 缺工具，只在登录节点向它补装所缺的包。
建系及绘图一般需要 ambertools、parmed、openbabel、matplotlib、reportlab，
并复用已有的 NumPy、RDKit、Meeko、PyMOL、PDBFixer 和 OpenMM。
GROMACS 加载默认 $HOME/apps/gromacs-2026.4-cuda/bin/GMXRC。
MD_ENV_PREFIX、MD_GMXRC 和 CONDA_EXE 可指定实际路径。
登录节点的 --check 检查输入和 Python 依赖，GROMACS 运行能力与 GPU 在计算节点确认。

直接调用 run_md_workflow.sh 时，Vina 盲搜盒同样默认每侧外扩 12 Å，exhaustiveness=1024。
位姿：保留所有构象，默认取第 1 名；从 Vina 导出时可用 --ranks 指定
首行为 pair,rank 的 CSV 选择替代位姿。
建系：ff14SB + GAFF2/AM1-BCC + TIP3P。默认 12 Å 水盒缓冲，约 0.15 M NaCl，
额外反离子中和。EM 的 Fmax 阈值为 1000 kJ/mol/nm。
AM1-BCC 原始 MOL2 保留为 ligand_gaff2.mol2。脚本把配体电荷残差均摊到该配体
各原子，以更高精度写出供 LEaP 使用的 ligand_leap.mol2。每原子调整上限为
0.0005 e，整分子调整上限为 0.01 e。超限会停止建系。
干体系与溶剂化体系均核对从 LEaP 读回的配体电荷。导出后重读 topol.top，
核对原子数和体系净电荷，
要求 AMBER 体系及导出的 GROMACS 拓扑均满足 |净电荷| < 0.0001 e。
system_summary.csv 记录修正量和导出拓扑的净电荷。GROMACS 的警告继续按原规则处理。
EM、NVT、NPT 和生产阶段各自启动 mdrun 时，会将 OMP_NUM_THREADS 与 -ntomp 设为相同值。
直接调用 run_md_workflow.sh 时，MD 默认 300 K，NVT 100 ps（1 fs），
NPT 200 ps（2 fs、1 bar），生产期 40 ns
（2 fs、1 bar），V-rescale 控温，NPT 与生产采用 C-rescale。此处使用无额外位置约束
的平衡方案，适合先做筛选试跑。分析前核查温度、密度及结构变化。
每个配对运行 1 条生产轨迹。正式比较可用独立种子和/或替代初始位姿补重复。
默认种子 42 同时用于 PDBFixer 补原子、RDKit 生成三维构象、每个 Vina 配对和 GROMACS
速度及各阶段随机种子。LEaP 先生成离子拓扑，最终水和离子坐标从未加盐的水盒按种子
确定，离子与溶质及其他离子保持至少 4 Å 最小镜像间距。`system_summary.csv` 记录种子。
MD_SEED 可覆盖这项默认值。VINA_SEED 可单独覆盖 Vina 的种子。
MD_REPLICATE 默认为 1，若指定其他正整数，GROMACS 种子为 MD_SEED + MD_REPLICATE - 1。
已有轨迹继续沿用原运行配置和检查点。

非标准组分处理及合理性见《非标准组分建模说明.md》。
脚本从 receptor_components.json 读取保留、移除和经过明确配置的结构修饰规则。
vina_templates/ 已含 HEM 对接模板。CYP2E1 的 4 组可以离线完成对接准备。
如 3LC4 采用 IC6 五配位模型，可按 CYP2E1_IC6使用说明.md 一次性安装 MD 参数，
再通过 MD_TARGET 和 MD_REUSE_DOCKING_FROM 只补跑 CYP2E1。
进入 MD 前仍需在 md_components/CYP2E1_3LC4/ 提供 receptor.leap 和配套参数。
兼容旧的 md_heme/CYP2E1_3LC4/ 参数目录。缺少 MD 参数的配对记录为
awaiting_component_parameters。其他配对独立执行。
只补做 CYP2E1 对接和位姿导出（也生成对应的报告）：
  MD_STAGE=dock MD_TARGET=CYP2E1_3LC4 bash ./run_md_one_click.sh

三、系统排查和交付

工作流输出到 data4md/md-run-随机ID/。jobs.json 对应 Slurm 作业，config.json
和 code/ 固定本轮提交的配置及脚本。查看：
  slurm/                         三阶段的标准输出与错误
  logs/                          各准备阶段日志
  component_preflight.csv       提交时检查到的非标准组分及其规则
  vina/receptor_components.csv  各非标准组分的保留、移除、模板和参数路径
  vina/preparation_failures.csv  新一轮 Vina 输入逐个失败原因
  poses/failed_pairs.csv         位姿导出失败原因
  systems/system_summary.csv     拓扑、离子数、净电荷、Fmax 和建系状态
  status/production/             逐配对记录 NVT、NPT、生产状态
  production/<配对名>/           tpr、edr、cpt、xtc、GROMACS 日志
  visualization-作业ID/workflow_audit.csv    全部预期配对的第一处问题
  visualization-作业ID/reports.csv           PDF 和轨迹图生成情况
  visualization-作业ID/pdf/<配对名>.pdf     每对一份 PDF

如果只看到提交编号，可用 squeue -j 作业号 看排队，sacct -j 作业号
--format=JobID,State,ExitCode,Elapsed 确认 TIMEOUT、OUT_OF_MEMORY 等。
工作流末端作业以非零状态提示存在待解决的配对，仍保留已输出的 PDF。
以 workflow_audit.csv 的 first_issue 和 detail 为入口，查看对应具体 logs。
每个配对都有独立六页 PDF。缺少数据时，对应图页标出原因。对接和建系结果保存在各自的目录。
建系 gmx grompp 失败时，汇总表摘录该命令的错误并给出完整日志路径。旧作业可
直接读取各配对目录中的 grompp.log。例如：
  find data4md -type f -path '*/LC16_CID_634081__CAR_1XVP/grompp.log' \
    -print -exec tail -n 70 {} \;
若末尾只有 Too many warnings，从整份日志中找原始 WARNING 和净电荷：
  grep -nEi -B 2 -A 5 'non-zero total charge|^WARNING [0-9]|Fatal error:' \
    data4md/md-run-实际目录名/systems/LC16_CID_634081__CAR_1XVP/grompp.log
Meeko 的 PDB 读取方式和补建种子记录在 vina/receptors/<受体名>.meeko.log。
同一补建结构依次用两种 Meeko PDB 读取方式处理，种子沿用该次配置。
若旧作业已有 Vina 和位姿结果，可用两个目录参数直接提交新一轮建系验证：
  previous_run=data4md/md-run-实际目录名
  bash ./run_md_workflow.sh --gpu --ns 1 \
    --vina-dir "$previous_run/vina" --poses-dir "$previous_run/poses"
该运行只包含所提供 Vina manifest 的配对。要补做缺少 PDBQT 的受体，使用原始输入启动。

PDF 按参考图固定六页。顺序为轨迹分析六联图、三维结合口袋、二维相互作用、
构象分析四联图、逐对氢键时间线、MM/PBSA 能量分解。图 1f 展示三维自由能景观。
trajectory_data/<配对名>/ 保存六张编号 PNG、RMSD 数值 CSV、占有率和聚类数据。
figure_manifest.csv 的 figures_unavailable 记录对应的数据缺口。
分析需临时保存约两份转换轨迹，确保 SLURM_TMPDIR 或输出目录有足够空间。
单条轨迹用于描述观察到的位姿变化。结合亲和力和功能效应需各自的方法支持。

四、排查 gmx --version 失败

如果日志显示 /lib64/libstdc++.so.6 缺少 GLIBCXX_3.4.29 或 CXXABI_1.3.13，
说明 GROMACS 进程找到了较旧的 C++ 运行库。run_md_one_click.sh 默认在各 Slurm
作业加载 gcc/12.4.0 和 cuda/12.4.1。脚本记录模块和编译器的库目录，并在每次
执行 GROMACS 时恢复这些路径。可通过 MD_GMX_MODULES 指定集群实际使用的模块。

如果上轮已经生成 Vina 和选定位姿，可从上轮 config.json 读取它们的目录，
在独立的运行目录补做建系、生产和报告：
  MD_REUSE_DOCKING_FROM=data4md/md-run-实际目录名 bash ./run_md_one_click.sh
这使用一键脚本当前的 MD 默认值，支持原来的时间参数与环境变量覆盖方式。
上一轮未成功导出的配对会继续出现在审计表里。若 Vina 或位姿文件已删除，直接启动
脚本即可从 data 下的原始 PDB 和 SDF 重新提交，包括对接。

登录节点的 --check 无法验证计算节点能否加载 GROMACS。先提交短诊断作业：
  MD_GMX_MODULES='gcc/12.4.0 cuda/12.4.1' sbatch -p batch gmx_check.slurm
所列模块与此前的编译配置一致。未使用模块的安装可省略该环境变量。
日志为 gmx-check-作业ID.log，包含节点 CPU 指令集、ldd 和进入 mdprep 前后
两次 gmx --version 的原始输出。GPU 诊断可另提交：
  MD_GMX_MODULES='gcc/12.4.0 cuda/12.4.1' sbatch -p NV4090 --gres=gpu:1 gmx_check.slurm

两次均报缺共享库时，按缺失库名称核对编译模块和驱动运行库。
只有进入 mdprep 后出错时，核对 Conda 加载的库版本与 GROMACS 的动态链接。
若提示缺 AVX-512，使用该分区 CPU 支持的 GROMACS 构建。
MD_GMX_CPU_RC 和 MD_GMX_GPU_RC 可分开指定 CPU 建系/分析和 GPU 生产的
GMXRC。建议使用相同 GROMACS 发布版本的对应构建。诊断脚本也可通过单个
位置参数指定待检查的 GMXRC。使用 --resume 续跑时仍读取已存的 GROMACS 配置。

新版把计算节点 GROMACS 错误写入 logs/gmx_prepare.log 或
logs/gmx_production_<配对名>.log。Vina 和位姿导出可先完成。GROMACS 初始化
失败时建系会标记为 blocked，最终排查表会保留具体的日志路径。修好计算节点
运行环境后，可在新的提交中用 --vina-dir 和 --poses-dir 复用这一轮已完成的结果。
