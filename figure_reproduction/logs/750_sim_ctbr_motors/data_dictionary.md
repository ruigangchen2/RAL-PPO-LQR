# 750 仿真转角跳控制记录

检查点为从 660 续训的 pair660_joint_750，路线为先 +Y 后 +X，每段指令 1 m，足端 10 cm 滚动。本次重跑沿用种子 964、128 个并行环境，取环境 45，与原图为同一对跳。以第一次离地为 0 s，每 0.005 s 一行，至 2.015 s 第二次触地。

- `750_trace_ctbr_motors.csv` 保存全部 404 帧。`750_pose_samples.csv` 对应原图两跳各七个标注时刻，列定义相同。
- `actor_[c,p,q,r]_raw` 是 PPO 网络末层输出，保留限幅前数值。750 为混合策略，网络原始 R 另存用于核对。
- `policy_[c,p,q,r]_raw` 是完整 750 策略交给环境的四通道动作，含 P/Q 转角修正及航向反馈 R。`policy_c_01` 是限幅、映射后的总推力指令，范围 0 至 1。`policy_[p,q,r]_rad_s` 是相应的机体系角速度请求，单位 rad/s。
- `policy_nominal_thrust_N` 是该 C 请求在标称电机模型、分配前对应的总推力。采用仿真器的非线性推力曲线，四台标称电机取相同输入。
- `executed_c_01` 与 `executed_[p,q,r]_rad_s` 是对应 5 ms 控制步经动作延时选择后，实际送给内环的请求。`policy_substep` 为 0 或 1，同一次 100 Hz 策略推理覆盖两个控制步。
- `motor0_cmd` 至 `motor3_cmd` 是混控分配后的电机目标指令。`motor0_thrust_N` 至 `motor3_thrust_N` 是同一控制步经过电机动态、传递延时和增益后的分电机推力，按仿真器原生 0 至 3 顺序排列。`motor_total_thrust_N` 是提交给物理引擎、沿机体 +Z 的合推力。单位均为 N。
- `measured_[p,q,r]_rad_s` 为仿真机体角速度，`body_v[x,y,z]_world_m_s` 为机体世界系线速度。表中保留原数据的姿态四元数、角度（度）、机体及足端位置（米）和足端水平速度（米/秒）。时间标签沿用原图的状态采样方式，控制量为同一内环调用中提交给物理引擎的力。

在安装了 NumPy 和 Matplotlib 的电脑上，运行 `python plot_controls.py` 即可由 CSV 重画控制图。`750_replay_events.json` 保存本次事件索引和落点指标。
