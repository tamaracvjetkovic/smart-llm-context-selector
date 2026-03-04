"""
build_java_graph.py - parse a java project and build a call/inheritance graph.

this script walks a java project directory, parses every .java file using the
`javalang` library, extracts method-level nodes and their call/inheritance edges,
and writes two json files consumed by the rust context engine:

  - graph.json  - networkx node-link format (nodes + directed edges)
  - ranges.json - maps each node id to its source file + line range

node id format: "package.Class#methodName/arity"
  example: "org.apache.kafka.clients.Metadata#fetch/0"

edge types:
  - call edge:        caller -> callee (method A calls method B)
  - inheritance edge: overriding method -> supertype method

usage:
  cd python/
  python build_java_graph.py

  by default, it looks for java sources in ../open-source/ (or ./open-source/).
  output is written to ../data/java/graph.json and ../data/java/ranges.json.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import javalang
import networkx as nx


# data model

@dataclass(frozen=True)
class MethodKey:
    """
    lookup key for resolving method calls by name and parameter count.

    example:
      MethodKey("fetch", 0)  -> matches any method named "fetch" with 0 parameters
    """
    method_name: str
    arity: int


@dataclass
class MethodNode:
    """
    represents a single java method extracted from the ast.

    attributes:
        node_id:     unique id in "package.Class#method/arity" format.
        fq_class:    fully qualified class name (e.g. "org.apache.kafka.clients.Metadata").
        method_name: short method name (e.g. "fetch").
        arity:       number of parameters.
        file_path:   absolute path to the .java source file.
        start_line:  first line of the method in the source file.
        end_line:    last line of the method (computed via brace matching).
        calls_raw:   raw call info: list of (qualifier, member, arity) tuples.
                     example: (None, "close", 0) means a call to close() with no qualifier.
                              ("client", "send", 2) means client.send(a, b).
        supertypes:  best-effort fully qualified names of extended/implemented types.

    example:
        MethodNode(
            node_id="org.apache.kafka.clients.Metadata#fetch/0",
            fq_class="org.apache.kafka.clients.Metadata",
            method_name="fetch",
            arity=0,
            file_path="/path/to/Metadata.java",
            start_line=42,
            end_line=55,
            calls_raw=[("cache", "get", 1), (None, "validate", 0)],
            supertypes=["org.apache.kafka.common.Closeable"],
        )
    """
    node_id: str
    fq_class: str
    method_name: str
    arity: int
    file_path: str
    start_line: int
    end_line: int
    calls_raw: List[Tuple[Optional[str], str, int]]
    supertypes: List[str]


# file discovery

def find_java_roots(project_root: str) -> List[str]:
    """
    find src/main/java directories in the project. falls back to the project root
    if no standard maven/gradle source roots are found.

    example:
      find_java_roots("/repo/kafka")
      -> ["/repo/kafka/clients/src/main/java", "/repo/kafka/core/src/main/java"]
    """
    roots: List[str] = []
    for root, _, _ in os.walk(project_root):
        if root.replace("\\", "/").endswith("/src/main/java"):
            roots.append(root)
    return roots if roots else [project_root]


# directories to exclude (tests, benchmarks, samples, examples).
EXCLUDE_DIR = (
    "/test/", "/tests/", "/test-", "/test_", "/testcommon/", "/test-common/",
    "/sample/", "/samples/",
    "/benchmark/", "/benchmarks/",
    "/jmh-benchmarks/",
    "/examples/",
)


def iter_java_files(roots: List[str]) -> List[str]:
    """
    recursively collect all .java files under the given roots,
    excluding test/benchmark/sample directories and module-info.java.

    example:
      iter_java_files(["/repo/kafka/clients/src/main/java"])
      -> ["/repo/.../Metadata.java", "/repo/.../Producer.java", ...]
    """
    out: List[str] = []
    for base in roots:
        for root, _, files in os.walk(base):
            norm = root.replace("\\", "/").lower()
            if any(x in norm for x in EXCLUDE_DIR):
                continue
            for file in files:
                if file.endswith(".java") and file != "module-info.java":
                    out.append(os.path.join(root, file))
    return out


# java parsing + range extraction

def read_file(file_path: str) -> str:
    """read an entire file as a utf-8 string."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def parse_java_file(source: str, file_path: str) -> Optional[javalang.tree.CompilationUnit]:
    """
    parse java source code into a javalang ast.
    returns None if parsing fails (logs a warning).
    """
    try:
        return javalang.parse.parse(source)
    except Exception as e:
        print(f"[parse error] {file_path}: {e}")
        return None


def compute_method_end_line(source: str, start_line: int) -> int:
    """
    find the end line of a method by matching braces from the first '{' after start_line.

    this is a simple heuristic that works well for standard java formatting.
    it counts opening and closing braces until they balance.

    example:
      source at line 10:  "public void foo() {"
      source at line 12:  "}"
      -> compute_method_end_line(source, 10) returns 12
    """
    lines = source.splitlines()
    if start_line < 1 or start_line > len(lines):
        return start_line

    text_from = "\n".join(lines[start_line - 1:])
    idx = text_from.find("{")
    if idx == -1:
        return start_line

    depth = 0
    for i, ch in enumerate(text_from[idx:], start=idx):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start_line + text_from[: i + 1].count("\n")

    return start_line


# import / type resolution helpers

def build_import_map(tree: javalang.tree.CompilationUnit) -> Dict[str, str]:
    """
    build a map from short class name to fully qualified import path.
    skips static imports and wildcard imports.

    example:
      import org.apache.kafka.clients.Metadata;
      -> {"Metadata": "org.apache.kafka.clients.Metadata"}
    """
    imports: Dict[str, str] = {}
    if not tree.imports:
        return imports

    for imp in tree.imports:
        if imp.static or imp.wildcard:
            continue
        short = imp.path.split(".")[-1]
        imports[short] = imp.path

    return imports


def get_type_name(type_node) -> str:
    """
    extract a readable type name from a javalang ast type node.

    handles both direct name attributes and nested .type references.
    returns an empty string if the type cannot be resolved.
    """
    if type_node is None:
        return ""
    name = getattr(type_node, "name", "")
    if not name and hasattr(type_node, "type"):
        name = getattr(type_node.type, "name", "")
    return name or ""


def qualify_type_name(type_name: str, package_name: str, imports: Dict[str, str]) -> str:
    """
    best-effort fully qualified name resolution for a type reference.

    resolution order:
      1. already qualified (contains ".") -> return as-is
      2. found in imports map -> use the import path
      3. starts with uppercase -> assume same package
      4. otherwise -> return raw name

    example:
      qualify_type_name("Metadata", "org.apache.kafka.clients", {"Metadata": "org.apache.kafka.clients.Metadata"})
      -> "org.apache.kafka.clients.Metadata"
    """
    if not type_name:
        return type_name
    if "." in type_name:
        return type_name
    if type_name in imports:
        return imports[type_name]
    if type_name[0].isupper():
        return f"{package_name}.{type_name}" if package_name else type_name
    return type_name


# ast extraction

def extract_nodes_from_file(file_path: str) -> List[MethodNode]:
    """
    parse a single java file and extract all method nodes with their metadata.

    for each method, this collects:
      - the node id (package.Class#method/arity)
      - source location (file, start_line, end_line)
      - raw call sites (for edge resolution later)
      - supertypes (for inheritance edges)

    example output for a file with one class and two methods:
      [
        MethodNode(node_id="com.example.Foo#bar/1", ...),
        MethodNode(node_id="com.example.Foo#baz/0", ...),
      ]
    """
    source = read_file(file_path)
    tree = parse_java_file(source, file_path)
    if not tree:
        return []

    package_name = tree.package.name if tree.package else ""
    imports = build_import_map(tree)

    nodes: List[MethodNode] = []

    for _, class_node in tree.filter(javalang.tree.ClassDeclaration):
        fq_class = f"{package_name}.{class_node.name}" if package_name else class_node.name

        # collect supertypes (extends + implements).
        supertypes: List[str] = []
        if class_node.extends:
            supertypes.append(
                qualify_type_name(get_type_name(class_node.extends), package_name, imports)
            )
        if class_node.implements:
            for impl in class_node.implements:
                supertypes.append(
                    qualify_type_name(get_type_name(impl), package_name, imports)
                )

        for method_node in class_node.methods:
            method_name = method_node.name
            arity = len(method_node.parameters or [])
            node_id = f"{fq_class}#{method_name}/{arity}"

            start_line = method_node.position.line if method_node.position else 1
            end_line = compute_method_end_line(source, start_line)

            # extract raw call sites from the method body.
            calls_raw: List[Tuple[Optional[str], str, int]] = []
            if method_node.body:
                for _, call_node in method_node.filter(javalang.tree.MethodInvocation):
                    qualifier = call_node.qualifier  # None / "this" / variable / class
                    member = call_node.member
                    call_arity = len(call_node.arguments or [])
                    calls_raw.append((qualifier, member, call_arity))

            nodes.append(MethodNode(
                node_id=node_id,
                fq_class=fq_class,
                method_name=method_name,
                arity=arity,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                calls_raw=calls_raw,
                supertypes=supertypes,
            ))

    return nodes


# index building + call resolution

def build_indexes(nodes: List[MethodNode]):
    """
    build lookup indexes for fast call resolution.

    returns:
        class_index:  { fq_class -> { MethodKey -> node_id } }
                      for resolving calls with a known target class.
        global_index: { MethodKey -> [node_id, ...] }
                      for resolving calls without a qualifier (global fallback).

    example:
      class_index["com.example.Foo"][MethodKey("bar", 1)] = "com.example.Foo#bar/1"
      global_index[MethodKey("bar", 1)] = ["com.example.Foo#bar/1", "com.example.Baz#bar/1"]
    """
    class_index: Dict[str, Dict[MethodKey, str]] = {}
    global_index: Dict[MethodKey, List[str]] = {}

    for n in nodes:
        key = MethodKey(n.method_name, n.arity)
        class_index.setdefault(n.fq_class, {})[key] = n.node_id
        global_index.setdefault(key, []).append(n.node_id)

    return class_index, global_index


def resolve_call_candidates(
    caller_node: MethodNode,
    qualifier: Optional[str],
    member: str,
    call_arity: int,
    class_index: Dict[str, Dict[MethodKey, str]],
    global_index: Dict[MethodKey, List[str]],
) -> List[str]:
    """
    resolve a method call to candidate target node ids.

    resolution heuristic (in order):
      1. no qualifier or "this" -> look in the same class.
      2. qualifier starts with uppercase -> treat as a class name, match known classes.
      3. fallback: if the method name+arity is globally unique, use that.

    example:
      - call: this.validate(x)       -> resolve in same class
      - call: MetadataCache.get(key)  -> resolve in class ending with "MetadataCache"
      - call: helper.process()        -> global fallback (only if unique)
    """
    key = MethodKey(member, call_arity)

    # 1) same-class resolution (qualifier is None or "this").
    if qualifier is None or qualifier == "this":
        target = class_index.get(caller_node.fq_class, {}).get(key)
        return [target] if target else []

    # 2) qualifier looks like a class name (starts with uppercase).
    if qualifier and qualifier[0].isupper():
        candidates: List[str] = []
        possible_classes = [
            cls for cls in class_index.keys()
            if cls.endswith("." + qualifier) or cls == qualifier
        ]
        for cls in possible_classes:
            t = class_index.get(cls, {}).get(key)
            if t:
                candidates.append(t)
        return candidates

    # 3) global unique fallback.
    maybe = global_index.get(key, [])
    return maybe if len(maybe) == 1 else []


# graph construction

def build_graph(nodes: List[MethodNode]) -> nx.DiGraph:
    """
    build a directed graph from extracted method nodes.

    adds two types of edges:
      - call edges:        caller -> callee (resolved from calls_raw)
      - inheritance edges: overriding method -> supertype method

    self-loops are excluded.

    example:
      if Foo#bar/0 calls Baz#qux/1, an edge Foo#bar/0 -> Baz#qux/1 is added.
      if Foo extends Base and both have method run/0, an edge Foo#run/0 -> Base#run/0 is added.
    """
    class_index, global_index = build_indexes(nodes)

    g = nx.DiGraph()

    # add all method nodes to the graph.
    for n in nodes:
        g.add_node(n.node_id, fq_class=n.fq_class, method=n.method_name, arity=n.arity)

    # add call edges.
    for n in nodes:
        caller = n.node_id
        for qualifier, member, call_arity in n.calls_raw:
            candidates = resolve_call_candidates(
                n, qualifier, member, call_arity, class_index, global_index
            )
            for callee in candidates:
                if callee and callee != caller:  # avoid self-loops
                    g.add_edge(caller, callee)

    # add inheritance edges (overriding method -> supertype method).
    for n in nodes:
        impl = n.node_id
        key = MethodKey(n.method_name, n.arity)
        for st in n.supertypes:
            super_node = class_index.get(st, {}).get(key)
            if super_node and super_node != impl:
                g.add_edge(impl, super_node)

    return g


# output writers

def write_outputs(project_root: str, out_dir: str, nodes: List[MethodNode], graph: nx.DiGraph):
    """
    write graph.json (node-link format) and ranges.json to the output directory.

    - graph.json:  networkx node-link data, ready for the rust engine.
    - ranges.json: maps node ids to source file + line range, used by the
                   rust packing step to know how many lines each snippet takes.

    example ranges.json entry:
      "org.apache.kafka.clients.Metadata#fetch/0": {
        "file": "clients/src/main/java/.../Metadata.java",
        "start_line": 42,
        "end_line": 55,
        "fq_class": "org.apache.kafka.clients.Metadata",
        "method": "fetch",
        "arity": 0
      }
    """
    os.makedirs(out_dir, exist_ok=True)

    # write graph.json.
    graph_out = os.path.join(out_dir, "graph.json")
    with open(graph_out, "w", encoding="utf-8") as f:
        json.dump(nx.node_link_data(graph), f, indent=2)

    # write ranges.json.
    ranges = {
        n.node_id: {
            "file": os.path.relpath(n.file_path, project_root).replace("\\", "/"),
            "start_line": n.start_line,
            "end_line": n.end_line,
            "fq_class": n.fq_class,
            "method": n.method_name,
            "arity": n.arity,
        }
        for n in nodes
    }

    ranges_out = os.path.join(out_dir, "ranges.json")
    with open(ranges_out, "w", encoding="utf-8") as f:
        json.dump(ranges, f, indent=2)

    print(f"Saved: {graph_out}")
    print(f"Saved: {ranges_out}")


# main

def main():
    """
    entry point: discover java files, parse them, build the graph, write outputs.

    expects the open-source project to be at ../open-source/ (relative to this script).
    output goes to ../data/java/.
    """
    project_root = "../open-source"
    if not os.path.exists(project_root):
        project_root = "./open-source"

    roots = find_java_roots(project_root)
    print("Using Java roots:")
    for r in roots:
        print("  -", r)

    java_files = iter_java_files(roots)
    print(f"Found {len(java_files)} .java files")

    nodes: List[MethodNode] = []
    for fp in java_files:
        nodes.extend(extract_nodes_from_file(fp))

    print(f"Extracted {len(nodes)} methods")

    graph = build_graph(nodes)
    print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")

    out_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "java",
    )
    write_outputs(project_root, out_dir, nodes, graph)


if __name__ == "__main__":
    main()
