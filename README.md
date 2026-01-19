# ETF数据获取程序

## 虚拟环境使用方法

### Windows系统

在CMD中激活虚拟环境：
```bash
venv\Scripts\activate
```

在PowerShell中激活虚拟环境：
```bash
venv\Scripts\Activate.ps1
```

### 运行程序

激活虚拟环境后，运行：
```bash
python Momentum.py
```

### 退出虚拟环境

```bash
deactivate
```

## 配置文件

编辑 `config.yaml` 文件来设置：
- 标的列表（可添加多个ETF代码）
- 日期范围
- 复权方式（前复权/后复权/不复权）
- 周期（日线/周线/月线）
- 输出和可视化选项

## 依赖安装

如需重新安装依赖：
```bash
venv\Scripts\pip install -r requirements.txt
```
