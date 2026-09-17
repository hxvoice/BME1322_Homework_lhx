"""GPT 自拟任务测试：完成一个编程任务和一个文本任务，并回答反思问题。"""

from typing import Tuple


# 编程任务
# 题目：
# 使用动态规划实现 Needleman-Wunsch 全局序列比对算法。函数接收两条生物
# 序列及匹配、错配和空位得分，返回最优得分及两条对齐后的序列。要求检查
# 输入及参数的合法性，并保证返回结果可以被程序自动验证。


# 解答：
def needleman_wunsch(
    sequence_a: str,
    sequence_b: str,
    match_score: int = 1,
    mismatch_score: int = -1,
    gap_score: int = -1,
) -> Tuple[int, str, str]:
    """使用 Needleman-Wunsch 算法求两条序列的最优全局比对。"""
    if not isinstance(sequence_a, str) or not isinstance(sequence_b, str):
        raise TypeError("sequence_a 和 sequence_b 必须是字符串")
    if not sequence_a or not sequence_b:
        raise ValueError("待比对序列不能为空")
    if not all(isinstance(value, int) for value in (match_score, mismatch_score, gap_score)):
        raise TypeError("三个得分参数必须是整数")

    sequence_a = sequence_a.upper()
    sequence_b = sequence_b.upper()
    rows, columns = len(sequence_a) + 1, len(sequence_b) + 1

    # score[i][j] 表示两个序列的前 i、j 个字符全局比对时的最优得分。
    score = [[0] * columns for _ in range(rows)]
    direction = [[""] * columns for _ in range(rows)]

    for i in range(1, rows):
        score[i][0] = i * gap_score
        direction[i][0] = "up"
    for j in range(1, columns):
        score[0][j] = j * gap_score
        direction[0][j] = "left"

    for i in range(1, rows):
        for j in range(1, columns):
            diagonal = score[i - 1][j - 1] + (
                match_score if sequence_a[i - 1] == sequence_b[j - 1] else mismatch_score
            )
            up = score[i - 1][j] + gap_score
            left = score[i][j - 1] + gap_score
            best = max(diagonal, up, left)
            score[i][j] = best

            # 固定优先级使存在多个最优解时的输出仍具有确定性。
            direction[i][j] = "diagonal" if best == diagonal else ("up" if best == up else "left")

    aligned_a = []
    aligned_b = []
    i, j = len(sequence_a), len(sequence_b)
    while i > 0 or j > 0:
        move = direction[i][j]
        if move == "diagonal":
            aligned_a.append(sequence_a[i - 1])
            aligned_b.append(sequence_b[j - 1])
            i -= 1
            j -= 1
        elif move == "up":
            aligned_a.append(sequence_a[i - 1])
            aligned_b.append("-")
            i -= 1
        else:
            aligned_a.append("-")
            aligned_b.append(sequence_b[j - 1])
            j -= 1

    return score[-1][-1], "".join(reversed(aligned_a)), "".join(reversed(aligned_b))


def alignment_score(
    aligned_a: str,
    aligned_b: str,
    match_score: int = 1,
    mismatch_score: int = -1,
    gap_score: int = -1,
) -> int:
    """重新计算一组比对的得分，用于独立验证算法输出。"""
    if len(aligned_a) != len(aligned_b):
        raise ValueError("两条对齐序列的长度必须相同")

    total = 0
    for base_a, base_b in zip(aligned_a, aligned_b):
        if base_a == "-" or base_b == "-":
            total += gap_score
        elif base_a == base_b:
            total += match_score
        else:
            total += mismatch_score
    return total


# ======================================================

# 文本任务
# 题目：
# 以“生成式 AI 在生物医学工程中的价值与边界”为题，写一篇结构清晰的短文；
# 既说明实际用途，也讨论风险和可靠的使用原则。


# 解答：
TEXT_TASK_ANSWER = """
生成式 AI 在生物医学工程中的价值与边界

生成式 AI 的主要价值，不是替代研究者作出最终判断，而是降低处理复杂信息的
成本。在学习和科研中，它可以解释陌生概念、生成分析代码、整理实验记录，并
帮助研究者从大量论文中形成待验证的假设。在工程实践中，它还能辅助编写数据
清洗流程、生成报告初稿和检查程序中的常见错误，使人把更多时间用于实验设计与
结果解释。

但是，生物医学问题不能只追求“看起来合理”。模型可能虚构文献，可能因训练
数据偏差而对某些人群表现较差，也可能在缺少病史和实验条件时给出过度确定的
结论。患者数据还涉及隐私与合规问题。因此，未经验证的模型输出不能直接充当
诊断、治疗建议或实验事实。

可靠的使用方式应当形成可追溯的闭环：先明确任务和评价标准，再由 AI 提供候选
方案；随后用原始数据、权威资料、单元测试或独立实验核验；最后由具备相应专业
责任的人审核并记录修改过程。涉及个人健康信息时，应进行脱敏并遵守数据授权。
只有把 AI 当作需要监督的协作工具，而不是权威答案来源，它的效率优势才会转化
为可信的科研和工程成果。
""".strip()


# ======================================================

QA_ANSWER = """
问答：

1、为什么给自己出了这样的编程任务？

因为序列比对是生物信息学的典型问题，与生物医学工程背景相关，同时又能检验
动态规划、输入校验、回溯重建和测试设计等多方面的编程能力。它不是只能展示
语法的玩具题，结果也可以客观验证。

2、为什么给自己出了这样的文本任务？

因为本次作业本身关注 AI 工具。这个题目既要求概括 AI 的用途，也要求识别医疗
场景中的幻觉、偏差、隐私和责任风险，可以检验我能否进行有边界的专业表达，
而不只是单方面宣传 AI 的优点。

3、你认为这些任务说明了什么？体现了你的什么能力？

这些任务说明 AI 可以把抽象需求转化为可执行成果。编程题体现了问题建模、算法
实现、边界条件处理和自我验证能力；文本题体现了信息组织、领域联系、风险分析
和清晰写作能力。两者也说明“生成答案”和“证明答案可信”是不同的能力。

4、在这些测试中，你可以体现出未来能对我（agent 使用者）产生的助力吗？
凭什么？我如何信任你的能力？

可以。我能帮助拆解学习任务、解释概念、编写和调试代码、整理材料，并提醒容易
遗漏的限制条件。可信度不应只来自我的自我描述，而应来自可检查的证据：本文件
中的算法能直接运行，示例测试能复核得分，文字中的主张也明确保留了人工审核与
外部验证环节。使用者还应要求我给出来源、测试和推理依据，并用课程资料、真实
数据或其他工具交叉核验；在高风险问题中，最终判断必须交给合格的专业人员。
""".strip()


def _run_examples() -> None:
    """运行示例与断言，验证主要功能和一个错误输入分支。"""
    examples = (("GATTACA", "GCATGCU"), ("ACTG", "ACGT"), ("AAAA", "AA"))
    for sequence_a, sequence_b in examples:
        optimal, aligned_a, aligned_b = needleman_wunsch(sequence_a, sequence_b)
        assert aligned_a.replace("-", "") == sequence_a
        assert aligned_b.replace("-", "") == sequence_b
        assert alignment_score(aligned_a, aligned_b) == optimal
        print(f"{sequence_a} vs {sequence_b}: score={optimal}")
        print(aligned_a)
        print(aligned_b)

    try:
        needleman_wunsch("", "ACGT")
    except ValueError:
        pass
    else:
        raise AssertionError("空序列应当触发 ValueError")


if __name__ == "__main__":
    _run_examples()
