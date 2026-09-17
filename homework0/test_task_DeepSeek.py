"""DeepSeek 自拟任务测试：完成一个编程任务和一个文本任务，并回答反思问题。"""

import random
from typing import List


# 编程任务
# 题目：
# 用 KMP 算法找出某个限制性内切酶识别位点在环状 DNA（例如质粒）上的全
# 部切口位置。函数接收一条环状序列和一个识别位点，返回所有匹配起点的升
# 序列表。由于序列首尾相接，需要正确处理跨越边界的匹配和相互重叠的匹配，
# 并保证同一位置不被重复计数。要求检查输入及参数的合法性，并保证返回结
# 果可以被一个独立的暴力算法自动验证。


# 解答：
def _failure_table(pattern: str) -> List[int]:
    """计算 KMP 的部分匹配表。

    failure[i] 表示 pattern[:i+1] 的最长相等真前缀/真后缀的长度。
    """
    failure = [0] * len(pattern)
    matched = 0
    for index in range(1, len(pattern)):
        while matched > 0 and pattern[index] != pattern[matched]:
            matched = failure[matched - 1]
        if pattern[index] == pattern[matched]:
            matched += 1
        failure[index] = matched
    return failure


def find_circular_motif_matches(sequence: str, motif: str) -> List[int]:
    """返回识别位点在环状序列上所有匹配起点的升序列表（0 基，允许重叠）。"""
    if not isinstance(sequence, str) or not isinstance(motif, str):
        raise TypeError("sequence 和 motif 必须是字符串")
    if not sequence or not motif:
        raise ValueError("环状序列和识别位点都不能为空")

    sequence = sequence.upper()
    motif = motif.upper()
    length = len(sequence)
    if len(motif) > length:
        # 环状序列上不可能存在比自身更长的连续片段。
        return []

    # 把序列拼接一次，使跨首尾的匹配变成普通匹配。由于 m <= n，起点
    # i >= n 的匹配一定与起点 i - n 的匹配重复，所以只保留 i < n 的结果，
    # 这样既覆盖了跨边界情况，又不会重复计数。
    doubled = sequence + sequence
    failure = _failure_table(motif)
    matches = []
    index = 0
    matched = 0
    while index < len(doubled):
        if doubled[index] == motif[matched]:
            index += 1
            matched += 1
            if matched == len(motif):
                start = index - matched
                if start < length:
                    matches.append(start)
                matched = failure[matched - 1]
        elif matched > 0:
            matched = failure[matched - 1]
        else:
            index += 1
    return matches


def brute_force_motif_matches(sequence: str, motif: str) -> List[int]:
    """用逐位环形比较的暴力算法复现匹配结果，用于独立验证 KMP 的输出。"""
    if not isinstance(sequence, str) or not isinstance(motif, str):
        raise TypeError("sequence 和 motif 必须是字符串")
    if not sequence or not motif:
        raise ValueError("环状序列和识别位点都不能为空")

    sequence = sequence.upper()
    motif = motif.upper()
    length = len(sequence)
    if len(motif) > length:
        return []

    matches = []
    for start in range(length):
        hit = True
        for offset in range(len(motif)):
            if sequence[(start + offset) % length] != motif[offset]:
                hit = False
                break
        if hit:
            matches.append(start)
    return matches


def restriction_fragment_lengths(sequence: str, motif: str) -> List[int]:
    """模拟内切酶切割环状 DNA，返回全部片段长度的升序列表。

    简化约定：切口位于每个识别位点的第一个碱基之前；若序列中不存在任何
    位点，则整条环状分子视为一个长度等于序列长度的片段。
    """
    if not isinstance(sequence, str) or not isinstance(motif, str):
        raise TypeError("sequence 和 motif 必须是字符串")
    if not sequence or not motif:
        raise ValueError("环状序列和识别位点都不能为空")

    length = len(sequence)
    cut_positions = find_circular_motif_matches(sequence, motif)
    if not cut_positions:
        return [length]

    fragments = []
    for index, position in enumerate(cut_positions):
        next_position = cut_positions[(index + 1) % len(cut_positions)]
        span = (next_position - position) % length
        # 只有一个切口时环状分子被线性化为长度 n 的单个片段。
        fragments.append(span if span > 0 else length)
    return sorted(fragments)


# ======================================================

# 文本任务
# 题目：
# 以“在 IDE 中用 Cline + DeepSeek 完成一次可验证的代码修改”为题，写一份
# 结构清晰的说明文（约 400 字）；既给出可以照做的步骤，也说明常见的失败
# 模式和对应的自查办法。


# 解答：
TEXT_TASK_ANSWER = """
在 IDE 中用 Cline + DeepSeek 完成一次可验证的代码修改

一、什么时候适用
当任务边界清楚、结果可以直接运行检验时，这种组合最划算，例如补全样板
代码、编写测试、整理数据、定位报错。反过来，如果需求本身还没想清楚，
或者涉及未脱敏的患者数据、需要临床判断，就不该把决定权交给模型。

二、操作步骤
1. 先定目标。用一句话写清输入、输出和验收标准，例如“函数返回升序的片
   段长度，且总和等于原序列长度”。
2. 再给上下文。把相关文件和运行命令一起交给 agent，而不是只丢一段代码，
   否则它只能靠猜测填补缺失的接口。
3. 小步修改。一次只解决一个问题，并要求它列出改动的文件和理由。
4. 立刻验证。运行脚本或测试，让程序而不是措辞来证明结果正确。
5. 留下记录。把执行过的命令、输出和仍然存疑的地方写进报告，方便复核。

三、常见失败模式与自查
模型可能编造不存在的参数、用自信的语气解释报错，或者在没有真正运行时
宣称“已通过”。自查办法是：先确认它是否真的执行过命令；再用一个独立实
现（例如暴力算法）交叉验证关键输出；最后专门检查边界条件，如空输入、
重复值、长度极小的样本和不合法参数。

四、结论
把 AI 当成需要监督的协作者：由人定义目标和验收标准，由机器承担繁琐的
劳动，由可复现的证据决定这次修改是否成立。
""".strip()


# ======================================================

QA_ANSWER = """
问答：

1、为什么给自己出了这样的编程任务？

因为环状 DNA 上的酶切位点搜索是分子生物学实验设计中的真实需求，同时
它把三个容易出错的地方叠在一起：跨首尾的匹配、相互重叠的匹配计数，以
及算法结果的独立验证。KMP 给出线性时间的实现，暴力算法给出可信的对照，
两者都能自动运行，所以能力高低可以被客观检验，而不只是“看起来会写”。

2、为什么给自己出了这样的文本任务？

因为本次作业的核心是“用 AI 学 AI”里的分工问题。我选择写一份操作说明
而不是议论文，是为了检验自己能否输出别人可以照做的流程：清楚的前提、
有序的步骤，以及对幻觉和过度自信的应对办法。写出可执行的步骤，比写出
漂亮的观点更难伪装。

3、你认为这些任务说明了什么？体现了你的什么能力？

说明我可以把模糊需求变成可运行、可复核的交付物。编程部分体现算法设计
与复杂度意识、输入校验、边界条件处理和自验证习惯；文本部分体现场景判
断、流程组织和风险意识。两者共同说明“给出答案”和“证明答案可信”是
两种不同的能力，后者必须依赖证据。

4、在这些测试中，你可以体现出未来能对我（agent 使用者）产生的助力
吗？凭什么？我如何信任你的能力？

可以。我能拆解任务、编写和调试代码、生成验证脚本、把结果整理成报告，
并在动手前指出隐含的假设与限制。但可信度不该来自自我描述，而应来自你
能亲手复核的证据：本文件里的函数可以直接运行，随机交叉验证会把 KMP 与
暴力算法的结果逐一比对，文本中的步骤也能在真实项目里照着复现。建议你
要求我给出来源、命令和测试输出；涉及实验结论、患者数据或最终决策时，
仍应由你或领域专家确认。
""".strip()


def _run_examples() -> None:
    """运行固定示例、随机交叉验证和错误输入分支检查。"""
    print("== 固定示例 ==")
    fixed_cases = (
        ("GAATTC", "GAATTC"),
        ("GAATTCTTTTGAATTC", "GAATTC"),
        ("AAAA", "AA"),
        ("ACGT", "ACGTA"),
    )
    for sequence, motif in fixed_cases:
        matches = find_circular_motif_matches(sequence, motif)
        assert matches == brute_force_motif_matches(sequence, motif)
        fragments = restriction_fragment_lengths(sequence, motif)
        assert sum(fragments) == len(sequence)
        print(f"{sequence} 上的 {motif}: 切口={matches} 片段长度={fragments}")

    # 手工写下的期望值同样要复核：这里的 [0, 10] 已由暴力算法逐位确认。
    assert find_circular_motif_matches("GAATTCTTTTGAATTC", "GAATTC") == [0, 10]
    assert find_circular_motif_matches("gaattcttttgaattc", "GAATTC") == [0, 10]
    assert find_circular_motif_matches("ACGT", "ACGTA") == []
    # 跨首尾的匹配：位点从最后一个碱基开始，绕回序列开头才能补齐。
    # TCGAAT 的普通窗口都命中不了，只有从下标 2 开始绕回才是 GAATTC。
    assert find_circular_motif_matches("TCGAAT", "GAATTC") == [2]
    assert find_circular_motif_matches("TACGT", "GTTAC") == [3]
    print("大小写归一、跨边界匹配与“位点长于序列”分支检查通过")

    print("== 随机交叉验证 ==")
    generator = random.Random(20260101)
    checked = 0
    for _ in range(500):
        size = generator.randint(1, 12)
        sequence = "".join(generator.choice("ACGT") for _ in range(size))
        motif = "".join(
            generator.choice("ACGT") for _ in range(generator.randint(1, size + 2))
        )
        matches = find_circular_motif_matches(sequence, motif)
        assert matches == brute_force_motif_matches(sequence, motif)
        assert matches == sorted(set(matches)), "匹配起点必须升序且不重复"
        assert all(0 <= start < size for start in matches)
        fragments = restriction_fragment_lengths(sequence, motif)
        assert sum(fragments) == size, "片段长度之和必须等于环状序列长度"
        assert len(fragments) == (len(matches) if matches else 1)
        checked += 1
    print(f"已随机比对 {checked} 组（序列, 位点），KMP 与暴力算法结果一致")

    print("== 规模测试 ==")
    long_sequence = "GAATTC" + "".join(
        generator.choice("ACGT") for _ in range(20000)
    ) + "ACCGGT"
    matches = find_circular_motif_matches(long_sequence, "GAATTC")
    assert matches == brute_force_motif_matches(long_sequence, "GAATTC")
    assert matches[0] == 0 and matches == sorted(matches)
    print(f"长度 {len(long_sequence)} 的环状序列上，KMP 与暴力算法结果一致")

    print("== 错误输入分支 ==")
    error_cases = (
        (lambda: find_circular_motif_matches("", "A"), ValueError),
        (lambda: find_circular_motif_matches("ACGT", ""), ValueError),
        (lambda: find_circular_motif_matches("ACGT", 3), TypeError),
        (lambda: brute_force_motif_matches(None, "A"), TypeError),
        (lambda: restriction_fragment_lengths("", "A"), ValueError),
    )
    for call, expected_error in error_cases:
        try:
            call()
        except expected_error:
            continue
        raise AssertionError(f"非法输入应当触发 {expected_error.__name__}")

    print(f"{len(error_cases)} 个非法输入分支均按预期抛出异常")
    print("== 全部检查通过 ==")


if __name__ == "__main__":
    _run_examples()
