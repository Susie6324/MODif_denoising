import requests
url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
headers = {"Authorization": "5fb58884b14549be90e90f23f2336c0a.apJY9XpGCNWWBSWH"}
data = {
    "model": "glm-4.5-air",  # 指定 GLM-4.5-Air
    "messages": [{"role": "user", "content": "用 Python 写一个快速排序算法"}]
}
response = requests.post(url, headers=headers, json=data)
print(response)