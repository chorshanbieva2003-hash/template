import re
import datasets

_URL = {
    "train": ["scenarios.zip"],
}

_DESCRIPTION = """Scenic driving scenario dataset"""

class ScenicDrivingScenarioDataset(datasets.GeneratorBasedBuilder):

    VERSION = datasets.Version("1.0.0")

    def _info(self):
        return datasets.DatasetInfo(
            description=_DESCRIPTION,
            features=datasets.Features({
                "path": datasets.Value("string"),
                "description": datasets.Value("string"),
                "program": datasets.Value("string"),
                "map_and_model": datasets.Value("string"),
                "constants": datasets.Value("string"),
                "agent_behavior": datasets.Value("string"),
                "spatial_relations": datasets.Value("string"),
                "scenario_specification": datasets.Value("string"),
            }),
            supervised_keys=None,
            
        )

    def _split_generators(self, dl_manager):

        archives = dl_manager.download(_URL)

        return [
            datasets.SplitGenerator(
                name=datasets.Split.TRAIN,
                gen_kwargs={
                    "archives": [dl_manager.iter_archive(archive) for archive in archives["train"]],
                },
            ),
        ]
    
    def _generate_examples(self, archives):
        """Yields examples as (key, example) tuples."""
        idx = 0
        for archive in archives:
            for path, file in archive:

                program_full = file.read().decode("utf-8")

                description = re.search(r'description\s*=\s*"([^"]*)"', program_full)
                description = description.group(1).strip() if description else ""
                description = re.sub(r'#', '', description)
                description = re.sub(r'\n+', '\n', description)

                program = re.search(r'#################################\n# MAP AND MODEL\s*(.*?)$', program_full, re.DOTALL)
                program = program.group(0).strip() if program else ""

                map_and_model = re.search(r'# MAP AND MODEL\s*(.*?)# CONSTANTS', program_full, re.DOTALL)
                map_and_model = map_and_model.group(1).strip() if map_and_model else ""
                map_and_model = re.sub(r'#', '', map_and_model)
                map_and_model = re.sub(r'\n+', '\n', map_and_model)

                constants = re.search(r'# CONSTANTS\s*(.*?)# AGENT BEHAVIOR', program_full, re.DOTALL)
                constants = constants.group(1).strip() if constants else ""
                constants = re.sub(r'#', '', constants)
                constants = re.sub(r'\n+', '\n', constants)

                agent_behavior = re.search(r'# AGENT BEHAVIOR\s*(.*?)# SPATIAL RELATIONS', program_full, re.DOTALL)
                agent_behavior = agent_behavior.group(1).strip() if agent_behavior else ""
                agent_behavior = re.sub(r'#', '', agent_behavior)
                agent_behavior = re.sub(r'\n+', '\n', agent_behavior)

                spatial_relations = re.search(r'# SPATIAL RELATIONS\s*(.*?)# SCENARIO SPECIFICATION', program_full, re.DOTALL)
                spatial_relations = spatial_relations.group(1).strip() if spatial_relations else ""
                spatial_relations = re.sub(r'#', '', spatial_relations)
                spatial_relations = re.sub(r'\n+', '\n', spatial_relations)

                scenario_specification = re.search(r'# SCENARIO SPECIFICATION\s*(.*?)$', program_full, re.DOTALL)
                scenario_specification = scenario_specification.group(1).strip() if scenario_specification else ""
                scenario_specification = re.sub(r'#', '', scenario_specification)
                scenario_specification = re.sub(r'\n+', '\n', scenario_specification)

                yield idx, {
                    "path": path,
                    "description": description,
                    "program": program,
                    "map_and_model": map_and_model,
                    "constants": constants,
                    "agent_behavior": agent_behavior,
                    "spatial_relations": spatial_relations,
                    "scenario_specification": scenario_specification,
                }

                idx += 1


