import os
import json

# MinerU 会在这两个地方找配置文件
paths_to_check = [
    os.path.join(os.getcwd(), "magic-pdf.json"), # 你的 D 盘项目目录
    os.path.join(os.path.expanduser("~"), "magic-pdf.json") # 你的 C 盘用户目录
]

found = False
for path in paths_to_check:
    if os.path.exists(path):
        found = True
        print(f"🔍 逮到配置文件了: {path}")
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            old_mode = data.get("device-mode", "未知")
            
            if old_mode == "cuda":
                print(f"✨ 这个文件已经是 cuda 了，不用改。")
            else:
                data["device-mode"] = "cuda"
                with open(path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=4, ensure_ascii=False)
                print(f"✅ 强行篡改成功！已将 device-mode 从 '{old_mode}' 改为 'cuda'！")
                
        except Exception as e:
            print(f"❌ 修改失败: {e}")

if not found:
    print("⚠️ 奇怪，没有找到任何 magic-pdf.json 文件。")
    print("请确认你之前是否成功运行过 MinerU，它会在第一次运行时自动生成该文件。")