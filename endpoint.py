import os


DEFAULT_HF_HOME = "/mnt/disk/p_wangjie/hf_cache"
HF_HUB_CACHE = os.environ.get(
    "HF_HUB_CACHE",
    os.path.join(os.environ.get("HF_HOME", DEFAULT_HF_HOME), "hub"),
)


def _snapshot_path(model_dir, snapshot):
    return os.path.join(HF_HUB_CACHE, model_dir, "snapshots", snapshot)


def _model_id(repo_id, local_snapshot):
    return local_snapshot if os.path.isdir(local_snapshot) else repo_id


model_endpoint_dict = {'qwen': {'url': 'http://localhost:8000/v1/completions',
          'model_id': _model_id('Qwen/Qwen2.5-7B-Instruct',
                                _snapshot_path('models--Qwen--Qwen2.5-7B-Instruct',
                                               'a09a35458c702b33eeacc393d103063234e8bc28')),
          'domain': 'general',
          'model_card': '- **Domain**: General-purpose\n'
                        '- **Task Specialization**: \n'
                        '  - Instruction following\n'
                        '  - Text generation\n'
                        '  - Long text generation (over 8K tokens)\n'
                        '  - Understanding and generating structured data (e.g., tables, JSON)\n'
                        '  - Code generation and mathematics\n'
                        '  - Multilingual support (over 29 languages, including Chinese, English, French, Spanish, '
                        'Portuguese, German, Italian, Russian, Japanese, Korean, Vietnamese, Thai, Arabic, etc.)\n'
                        '- **Parameter Size**: 7.61B\n'
                        '- **Special Features**: \n'
                        '  - Fine-tuned for instruction-following tasks\n'
                        '  - Enhanced capabilities in coding and mathematics\n'
                        '  - Long-context support up to 128K tokens\n'
                        '  - Support for generating up to 8K tokens\n'
                        '  - Multilingual support across 29 languages\n'
                        '  - Utilizes YaRN for handling long texts beyond the default context length'},
 'qwen_coder': {'url': 'http://localhost:8001/v1/completions',
                'model_id': _model_id('Qwen/Qwen2.5-Coder-7B-Instruct',
                                      _snapshot_path('models--Qwen--Qwen2.5-Coder-7B-Instruct',
                                                     'c03e6d358207e414f1eca0bb1891e29f1db0e242')),
                'domain': 'code',
                'model_card': '- **Domain**: Coding\n'
                              '- **Task Specialization**: \n'
                              '  - Code generation\n'
                              '  - Code reasoning\n'
                              '  - Code fixing\n'
                              '- **Parameter Size**: 7.61B\n'
                              '- **Special Features**: \n'
                              '  - Instruction-tuned\n'
                              '  - Fine-tuned on 5.5 trillion training tokens including source code, text-code '
                              'grounding, Synthetic data, etc.\n'
                              '  - Supports long-context up to 128K tokens\n'
                              '  - Enhanced coding capabilities with performance comparable to GPT-4o\n'
                              '  - Comprehensive foundation for real-world applications such as Code Agents'},
 'mathstral': {'url': 'http://localhost:8002/v1/completions',
               'model_id': _model_id('mistralai/Mathstral-7B-v0.1',
                                     _snapshot_path('models--mistralai--Mathstral-7B-v0.1',
                                                    'ec3a48484ef241dfe03282edcb0f25e564923823')),
               'domain': 'math',
               'model_card': '- **Domain**: Math and Science\n'
                             '- **Task Specialization**: \n'
                             '  - Mathematical problem solving\n'
                             '  - Scientific inquiry\n'
                             '- **Parameter Size**: 7B (7 billion)\n'
                             '- **Special Features**: \n'
                             '  - Based on the Mistral 7B architecture\n'
                             '  - Designed for mathematical and scientific tasks\n'
                             '  - Includes a chat interface for interactive problem solving'},
 'biomedical_llama': {'url': 'http://localhost:8003/v1/completions',
                      'model_id': _model_id('ContactDoctor/Bio-Medical-Llama-3-8B',
                                            _snapshot_path('models--ContactDoctor--Bio-Medical-Llama-3-8B',
                                                           'd71486ab8c920f34afe37ec8a21c2035b83d7b2d')),
                      'domain': 'biomedical',
                      'model_card': '- **Domain**: Biomedical\n'
                                    '- **Task Specialization**: \n'
                                    '  - Biomedical question answering\n'
                                    '  - Clinical decision support\n'
                                    '  - Educational resource for biomedical knowledge expansion\n'
                                    '- **Parameter Size**: 8 billion\n'
                                    '- **Special Features**: \n'
                                    '  - Fine-tuned from the meta-llama/Meta-Llama-3-8B-Instruct model\n'
                                    '  - Trained on a custom "BioMedData" dataset containing over 500,000 diverse '
                                    'entries, including both synthetic and manually curated data\n'
                                    '  - Designed to understand and generate text related to various biomedical '
                                    'fields'},
 'finance_llama': {'url': 'http://localhost:8004/v1/completions',
                   'model_id': _model_id('instruction-pretrain/finance-Llama3-8B',
                                         _snapshot_path('models--instruction-pretrain--finance-Llama3-8B',
                                                        '49a6be686e9f3d0f910f5d092b0d98b087361bd8')),
                   'domain': 'finance',
                   'model_card': '- **Domain**: Finance\n'
                                 '- **Task Specialization**: \n'
                                 '  - Financial sentiment classification\n'
                                 '  - Financial fact-based question answering\n'
                                 '- **Parameter Size**: 8 billion parameters\n'
                                 '- **Special Features**: \n'
                                 '  - Pre-trained using the Instruction Pre-Training framework, which augments raw '
                                 'corpora with instruction-response pairs generated by an efficient instruction '
                                 'synthesizer\n'
                                 '  - Designed for domain-specific tasks, particularly in the finance domain\n'
                                 '  - Fine-tuned on domain-specific corpora with instruction-response pairs to enhance '
                                 'performance in finance-related tasks'},
 'saul': {'url': 'http://localhost:8005/v1/completions',
          'model_id': _model_id('Equall/Saul-7B-Instruct-v1',
                                _snapshot_path('models--Equall--Saul-7B-Instruct-v1',
                                               '2133ba7923533934e78f73848045299dd74f08d2')),
          'domain': 'legal',
          'model_card': '- **Domain**: Legal\n'
                        '- **Task Specialization**: Legal use cases involving generation, such as generating legal '
                        'documents or providing legal advice.\n'
                        '- **Parameter Size**: 7B\n'
                        '- **Special Features**: Built upon the Mistral-7B model and tailored for the legal domain.'},

 }
