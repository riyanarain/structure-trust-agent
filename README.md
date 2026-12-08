# structure-trust-agent

Code for the CS 286 / BIODS 276 project "Does Vision Help? Image Versus Text Evidence in an Agent That Judges Predicted Protein Structures."

A vision-language model is given an AlphaFold-predicted structure and decides which regions, and which domain placements, can be trusted. The central experiment gives the same underlying evidence as images (structure render, PAE plot), as text (binned pLDDT, PAE tables), or both, and compares the judgments with experimental PDB structures released after AlphaFold 2's training cutoff (2018-04-30). Further experiments vary the image design, add tools, and add a sequence-only baseline.

## Install

```
pip install -e '.[dev]'          # core + tests
pip install -e '.[gemini]'       # Gemini client (google-genai)
pip install -e '.[openai]'       # OpenAI-compatible client (for example Qwen2.5-VL served by vLLM)
pip install -e '.[esm]'          # ESM-2 plausibility tool (torch, transformers)
```

Foldseek must be on your PATH, with a PDB database built for it (`foldseek databases PDB data/fsdb/pdb data/fsdb/tmp`), to use the structural-support tools. Set `foldseek_db` in the config to that path. The database and its scratch folder take several GB.

## API keys

Never commit a key. Set one in your shell for the session.

- Gemini API (AI Studio): `export GEMINI_API_KEY=...`
- Vertex AI with an API key, billed to a Google Cloud project: `export GOOGLE_API_KEY=...` and `export STRUSTAGENT_VERTEX=1`, and make sure `GEMINI_API_KEY` is unset.

Model names differ by service. Pass the one your key can reach with `--model`.

## Check the offline pieces

```
python -m pytest
strustagent demo --out demo_out    # synthetic two-domain protein: images, text evidence and ground truth
```

## Run order

```
strustagent select                                   # candidate proteins -> data/manifest.json
strustagent fetch                                    # AlphaFold DB model + PAE and the experimental entry (resumable)
strustagent inspect                                  # counts, scoreable domain pairs, misplaced pairs
strustagent --config config_fs.json run --out runs/main --model <model-name> --require-pairs \
    --methods plddt_threshold pae_threshold notools:text notools:image notools:both \
              fixed:text fixed:image fixed:both agent:text agent:image agent:both
strustagent --config config_fs.json evaluate --runs runs/main
```

`--config` goes before the subcommand. Results are saved per protein and method, so an interrupted run resumes where it stopped. Model replies are cached in `.llm_cache`. Result folders are not committed (`runs/` is ignored).

A config is a small JSON file with any of the fields in `config.py`. The ones used here:

- `config_esm.json`: ESM-2 tool only.
- `config_only_region.json`, `config_only_pair.json`, `config_only_esm.json`: one tool each, for the single-tool ablation. These set `foldseek_db` to `data/fsdb/pdb`; edit the path if yours differs.
- Your own `config_fs.json`: `{"foldseek_db": "<path>", "tools": ["foldseek_support", "foldseek_pair_support", "esm2_plausibility"]}`. Add `"tool_policy": "encouraged"` to ask the model to call at least one tool.

## Methods

A method is `mode:condition`.

Modes:
- `notools`: one model call, no tools.
- `fixed`: every tool in the config is run on every protein before a single model call.
- `agent`: the model chooses tools in a JSON action loop, up to `max_steps`.

Evidence conditions:
- `text`: binned pLDDT, per-domain summary, and between-domain PAE as numbers.
- `image`: the predicted structure (colored by pLDDT and by domain) and the PAE matrix with domain bars.
- `both`: `image` and `text` together.
- `struct`, `matrix`: only the structure image, or only the PAE matrix.
- `imgprof`, `imgpae`, `imgcontact`: the two standard images plus one more. A pLDDT chart along the sequence, the structure colored by expected error when aligned on each domain of a pair, or a residue contact map.
- `seq`: the amino acid sequence and the domain list only, with no structural evidence. With the ESM tool this is the language-model-plus-ESM baseline.

Baselines that use no model: `plddt_threshold` and `pae_threshold`.

Every condition gets the same domain list (ids and residue ranges). Domains come from the PAE matrix, so even `seq` receives some structural information through the domain boundaries.

## Tools

- `foldseek_support`: structural neighbors for regions of the prediction.
- `foldseek_pair_support`: structural neighbors for two domains taken together, to check whether a similar arrangement is known.
- `esm2_plausibility`: ESM-2 (`esm2_t12_35M`) plausibility of a region's sequence.

No tool returns pLDDT or PAE numbers, otherwise the image-versus-text comparison would be meaningless.

## Analysis commands

```
strustagent evaluate --runs runs/main            # table, tool use by tool, paired comparisons, report.json
strustagent compare "runs/a#fixed:text" "runs/b#fixed:text"   # paired comparison across folders; first spec is the reference
strustagent stratify --runs runs/main --a image --b text      # where does condition A beat B, by protein and pair properties (exploratory)
strustagent calibration --runs runs/main --conds image text both --ref text   # how often each condition calls a pair reliable, AUROC, and a leave-one-protein-out refit threshold
strustagent figure <UNIPROT_ACC> --out figs      # example images for one protein
strustagent probe-eval --out runs/big_probe     # perception probe: model estimates against exact values
python scripts/make_figures.py --config config_fs.json --runs runs/big --lite runs/big_lite --probe runs/big_probe --out figures   # report figures
```

All intervals are bootstrap over proteins. With 137 proteins and many uncorrected comparisons, treat the stratified and secondary results as exploratory.

## Design notes

- Ground truth. Per-residue lDDT-Ca against the experimental structure (superposition-free). lDDT cannot see a rigidly misplaced domain, so domain-pair placement is scored separately. Superpose on one domain, measure the RMSD of the other (both directions averaged), call the pair misplaced above 5 angstroms, and only score a pair when both domains are internally accurate (under 4 angstroms) and have at least 20 resolved residues.
- Domains come from average-linkage clustering of the symmetrized PAE on residues with pLDDT of at least 70 (cut at 5 angstroms, at least 40 residues). Well-placed pairs with low PAE merge into one domain and are never scored, so the scored pairs lean toward ones PAE already flags.
- Leakage controls. Only experimental entries released after 2018-04-30 are used. Foldseek hits to the protein's own PDB entries are excluded, hits released after the cutoff are dropped (release dates are looked up from RCSB when `foldseek_date_filter` is on), and hits are deduplicated per PDB entry. Homologs deposited before the cutoff can still appear, which is the same information AlphaFold could have seen.
- Thresholds in `config.py` marked CHOICE are judgment calls. Justify them in the report or vary them.

## Status

The full pipeline has been run on real data (AlphaFold DB, RCSB, Foldseek, ESM-2, Gemini). The reported set has 389 proteins fetched (122 in UniProt order, the rest drawn at random with seed 0), 163 with multiple domains, and 137 with scoreable domain pairs (382 scored pairs, 148 misplaced). All reported experiments were run on these 137 proteins with Gemini 3.8 Flash, and the core conditions were repeated with Gemini 3.5 Flash-Lite. The pair-search-only ablation and the encouraged tool policy were run on subsets (70 and 40 proteins). The saved analysis outputs are in `results/`. The offline tests cover ground truth, domain detection, rendering, evidence construction, the agent loop (with a scripted model), baselines, statistics, caching, structure alignment and IO, the fetch logic, the Foldseek tools (with a fake executable), the probe, and the stratify and calibration analyses.

Limitations: n is modest, only one model family has been run, the domain definition depends on PAE, and the OpenAI-compatible client has not been run against a live server.
