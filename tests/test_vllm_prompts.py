from scripts.build_vllm_prompts import build_prompts, chat_token_count


class CharacterTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt
        return list(range(len(messages[0]["content"]) + 10))


def test_prompt_builder_measures_chat_template_and_hits_targets():
    tokenizer = CharacterTokenizer()
    records = build_prompts(tokenizer, [128, 512])

    assert len(records) == 6
    assert {record["target_prompt_tokens"] for record in records} == {128, 512}
    for record in records:
        assert record["measured_prompt_tokens"] == record["target_prompt_tokens"]
        assert chat_token_count(tokenizer, record["prompt"]) == record["measured_prompt_tokens"]
