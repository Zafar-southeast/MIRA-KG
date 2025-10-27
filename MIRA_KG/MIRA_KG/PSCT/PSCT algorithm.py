import json
import networkx as nx
import re

# === Load KG triples ===
def load_triplets(filepath):
    G = nx.Graph()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(',', maxsplit=2)
            if len(parts) == 3:
                h, r, t = map(str.strip, parts)
                G.add_edge(h, t, relation=r, weight=1)
    return G

# === Load QA data from JSONL ===
def load_jsonl(filepath):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

# === Find seed nodes from text in KG nodes ===
def find_seed_nodes(text, graph_nodes):
    text = text.lower()
    matches = []
    for node in graph_nodes:
        pattern = r'\b' + re.escape(node.lower()) + r'\b'
        if re.search(pattern, text):
            matches.append(node)
    return matches

# === Extract subgraph using PCST-style (Steiner tree) ===
def extract_pcst_subgraph(G, seed_nodes):
    seed_nodes = [s for s in seed_nodes if s and s in G]
    if len(seed_nodes) <= 1:
        return []

    components = list(nx.connected_components(G))
    component_map = {node: i for i, comp in enumerate(components) for node in comp}

    comp_to_seeds = {}
    for seed in seed_nodes:
        comp_id = component_map.get(seed)
        if comp_id is not None:
            comp_to_seeds.setdefault(comp_id, []).append(seed)

    all_triples = []
    for comp_id, comp_seeds in comp_to_seeds.items():
        if len(comp_seeds) < 2:
            continue
        subgraph_nodes = components[comp_id]
        G_sub = G.subgraph(subgraph_nodes)

        try:
            tree = nx.algorithms.approximation.steiner_tree(G_sub, comp_seeds, weight='weight')
        except Exception as e:
            print(f"⚠️ Steiner tree error for seeds {comp_seeds}: {e}")
            continue

        for u, v in tree.edges:
            if G.has_edge(u, v):
                rel = G[u][v].get('relation', 'related_to')
            elif G.has_edge(v, u):
                rel = G[v][u].get('relation', 'related_to')
                u, v = v, u
            else:
                rel = 'related_to'
            all_triples.append(f"{u}, {rel}, {v}")

    return all_triples

# === Main Pipeline ===
qa_path = r""
kg_path = r""
output_path = r""

dataset = load_jsonl(qa_path)
G = load_triplets(kg_path)
node_names = list(G.nodes)

with open(output_path, 'w', encoding='utf-8') as f_out:
    f_out.write('[\n')  # start of JSON array
    for idx, entry in enumerate(dataset):
        question = entry.get('question', '')
        answer = entry.get('answer', '')

        if 'image_caption' in entry:
            combined_text = question + ' ' + entry['image_caption']
        elif 'full_text' in entry:
            combined_text = question + ' ' + entry['full_text']
        else:
            combined_text = question

        seeds = find_seed_nodes(combined_text, node_names)
        subgraph = extract_pcst_subgraph(G, seeds)

        enriched_entry = entry.copy()
        enriched_entry['seed_nodes'] = seeds
        enriched_entry['subgraph'] = subgraph

        json.dump(enriched_entry, f_out, ensure_ascii=False, indent=2)
        if idx < len(dataset) - 1:
            f_out.write(',\n')  # comma between entries
        else:
            f_out.write('\n')   # last entry, no comma

       

    f_out.write(']\n')  # end of JSON array


