# Base class for language models

class Model:
    def __init__(self, name):
        """
        Args:
            name: name of the model
        """
        self.name = name
    
    def generate_response(self, prompt):
        """
        Generates a response to a prompt.
        Args:
            prompt: prompt to generate a response to
        Returns:
            response: response to the prompt
        """
        raise NotImplementedError

    def generate_batch(self, prompts, n_completions=1):
        """
        Generates responses to many prompts. Default implementation loops over
        ``generate_response`` so every Model subclass supports bulk submission;
        backends that can truly batch (e.g. vLLM) override this.
        Args:
            prompts: list of prompts
            n_completions: int (same for all prompts) or list[int] (per prompt)
        Returns:
            list (one per prompt) of lists of completion strings
        """
        if isinstance(n_completions, int):
            n_list = [n_completions] * len(prompts)
        else:
            n_list = list(n_completions)
        return [self.generate_response(p, n_completions=n) for p, n in zip(prompts, n_list)]
