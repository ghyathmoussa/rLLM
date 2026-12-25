//! XSD 1.0 schema → EBNF compiler.
//!
//! Every document accepted by the generated grammar is well-formed XML and
//! valid against the schema. Where XSD allows freedom that a context-free
//! grammar cannot express cheaply, we generate a valid *canonical subset*:
//!
//! - attributes are emitted in declaration order (XML attribute order is
//!   insignificant, so this loses no expressiveness for the consumer);
//! - `anyAttribute` is rejected (accepting only declared attributes would
//!   silently discard the wildcard's namespace semantics);
//! - `xs:any` admits the schema's own global elements when its namespace
//!   constraint allows them;
//! - patterns over restricted base types are rejected when their intersection
//!   cannot be represented exactly (CFG intersection is not computable in
//!   general);
//! - range facets are exact for integer types; range facets on other value
//!   families are rejected;
//! - identity constraints (`key`, `keyref`, `unique`) and XSD 1.1
//!   assertions are not context-free and are rejected.
//!
//! External references (`import`, `include`, `redefine`, `override`) are
//! rejected: the schema must be self-contained.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail};
use roxmltree::{Document, Node, NodeId};

use super::{
    builtin::{self, Ctx, Family},
    ebnf::{EbnfBuilder, repeat, string_literal},
    regex::xsd_pattern_to_ebnf,
};

pub const XSD_NS: &str = "http://www.w3.org/2001/XMLSchema";
const XSI_NS: &str = "http://www.w3.org/2001/XMLSchema-instance";

/// Largest `xs:all` group compiled exactly (2^n rules); larger groups fall
/// back to declaration order.
const MAX_EXACT_ALL: usize = 10;

/// Compiles a self-contained XSD into an XGrammar-compatible EBNF grammar
/// whose `root` rule accepts instance documents.
///
/// `root_element` selects the document element by (local) name; when `None`
/// any non-abstract global element may be the document element.
pub fn xsd_to_ebnf(xsd: &str, root_element: Option<&str>) -> Result<String> {
    let doc = Document::parse(xsd).context("XSD is not well-formed XML")?;
    validate_supported_schema(&doc)?;
    let mut compiler = Compiler::new(&doc)?;
    compiler.compile(root_element)
}

#[derive(Clone)]
struct AttrInfo {
    name: String,
    required: bool,
    value_rule: String,
}

#[derive(Clone)]
enum Content {
    Empty,
    /// Simple value rule; `bool` = the empty string is a valid value.
    Simple(String, bool),
    /// Particle expression; `bool` = the particle accepts no children.
    /// `mixed` interleaves character data.
    Particle(String, bool),
}

#[derive(Clone)]
struct ComplexInfo {
    attrs: Vec<AttrInfo>,
    content: Content,
    mixed: bool,
}

/// A reference to a simple type: either built in, or declared in the schema.
#[derive(Clone, Copy)]
enum SimpleRef<'a, 'i> {
    Builtin(&'a str),
    Node(Node<'a, 'i>),
}

/// A resolved `type=` reference.
enum TypeRef<'a, 'i> {
    Simple(SimpleRef<'a, 'i>),
    Complex(Node<'a, 'i>),
    /// `xs:anyType`.
    Any,
}

struct Compiler<'a, 'i> {
    tns: Option<&'a str>,
    elem_qualified: bool,
    attr_qualified: bool,
    elements: HashMap<&'a str, Node<'a, 'i>>,
    complex_types: HashMap<&'a str, Node<'a, 'i>>,
    simple_types: HashMap<&'a str, Node<'a, 'i>>,
    groups: HashMap<&'a str, Node<'a, 'i>>,
    attr_groups: HashMap<&'a str, Node<'a, 'i>>,
    attributes: HashMap<&'a str, Node<'a, 'i>>,
    /// Substitution group head (local name) → direct members.
    substitutes: HashMap<&'a str, Vec<Node<'a, 'i>>>,
    b: EbnfBuilder,
    elem_memo: HashMap<(NodeId, bool), String>,
    subst_memo: HashMap<NodeId, String>,
    complex_memo: HashMap<NodeId, ComplexInfo>,
    simple_memo: HashMap<(NodeId, Ctx), String>,
    needs_tns_prefix: bool,
    needs_xsi: bool,
}

fn is_xsd<'a, 'i>(n: &Node<'a, 'i>, local: &str) -> bool {
    n.is_element() && n.tag_name().name() == local && n.tag_name().namespace() == Some(XSD_NS)
}

fn xsd_bool(value: Option<&str>) -> bool {
    matches!(value.map(str::trim), Some("true" | "1"))
}

/// Reject XSD components whose semantics cannot be represented by the
/// context-free grammar emitted here.  It is important to reject these rather
/// than silently dropping them: dropping a constraint can make the generated
/// grammar accept an instance that the caller's schema rejects.
fn validate_supported_schema<'i>(doc: &Document<'i>) -> Result<()> {
    for n in doc.descendants().filter(|n| n.is_element()) {
        if n.tag_name().namespace() != Some(XSD_NS)
            || n.ancestors().any(|a| is_xsd(&a, "annotation"))
        {
            continue;
        }
        let name = n.tag_name().name();
        match name {
            "schema" | "element" | "complexType" | "simpleType" | "sequence" | "choice" | "all"
            | "group" | "any" | "attribute" | "attributeGroup" | "simpleContent"
            | "complexContent" | "extension" | "restriction" | "list" | "union" | "enumeration"
            | "pattern" | "length" | "minLength" | "maxLength" | "minInclusive"
            | "maxInclusive" | "minExclusive" | "maxExclusive" | "totalDigits"
            | "fractionDigits" | "annotation" => {}
            "import" | "include" | "redefine" | "override" => {
                bail!("xs:{name} is not supported: inline all referenced schemas into one document")
            }
            "key" | "keyref" | "unique" => bail!(
                "xs:{name} is not supported: identity constraints require cross-element state"
            ),
            "assert" | "assertion" => {
                bail!("xs:{name} is not supported: XPath assertions are not context-free")
            }
            "anyAttribute" => bail!(
                "xs:anyAttribute is not supported: arbitrary attributes cannot be represented safely"
            ),
            "whiteSpace" => bail!(
                "xs:whiteSpace is not supported: whitespace normalization is not represented safely"
            ),
            "explicitTimezone" => {
                bail!("xs:explicitTimezone is not supported for this grammar backend")
            }
            "notation" | "defaultOpenContent" | "openContent" | "defaultAttributes"
            | "alternative" => bail!("xs:{name} is not supported"),
            other => bail!("unsupported XSD component xs:{other}"),
        }
    }
    Ok(())
}

fn xsd_children<'a, 'i>(n: Node<'a, 'i>) -> impl Iterator<Item = Node<'a, 'i>> {
    n.children()
        .filter(|c| c.is_element() && c.tag_name().namespace() == Some(XSD_NS))
        .filter(|c| c.tag_name().name() != "annotation")
}

fn child<'a, 'i>(n: Node<'a, 'i>, local: &str) -> Option<Node<'a, 'i>> {
    xsd_children(n).find(|c| c.tag_name().name() == local)
}

/// `(minOccurs, maxOccurs)`; `None` max = unbounded.
fn occurs(n: &Node) -> Result<(u64, Option<u64>)> {
    let min = match n.attribute("minOccurs") {
        Some(v) => v.trim().parse().with_context(|| format!("invalid minOccurs {v:?}"))?,
        None => 1,
    };
    let max = match n.attribute("maxOccurs").map(str::trim) {
        Some("unbounded") => None,
        Some(v) => Some(v.parse().with_context(|| format!("invalid maxOccurs {v:?}"))?),
        None => Some(1),
    };
    if max.is_some_and(|m| m < min) {
        bail!("maxOccurs is smaller than minOccurs");
    }
    Ok((min, max))
}

/// XML-escapes a literal value for the given context.
fn xml_escape(s: &str, ctx: Ctx) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '"' if ctx == Ctx::Attr => out.push_str("&quot;"),
            c => out.push(c),
        }
    }
    out
}

fn local(qname: &str) -> &str {
    qname.rsplit(':').next().unwrap_or(qname)
}

impl<'a, 'i> Compiler<'a, 'i> {
    fn new(doc: &'a Document<'i>) -> Result<Self> {
        let schema = doc.root_element();
        if !is_xsd(&schema, "schema") {
            bail!("root element must be xs:schema in namespace {XSD_NS}");
        }
        let mut c = Self {
            tns: schema.attribute("targetNamespace"),
            elem_qualified: schema.attribute("elementFormDefault") == Some("qualified"),
            attr_qualified: schema.attribute("attributeFormDefault") == Some("qualified"),
            elements: HashMap::new(),
            complex_types: HashMap::new(),
            simple_types: HashMap::new(),
            groups: HashMap::new(),
            attr_groups: HashMap::new(),
            attributes: HashMap::new(),
            substitutes: HashMap::new(),
            b: EbnfBuilder::new(),
            elem_memo: HashMap::new(),
            subst_memo: HashMap::new(),
            complex_memo: HashMap::new(),
            simple_memo: HashMap::new(),
            needs_tns_prefix: false,
            needs_xsi: false,
        };
        for n in xsd_children(schema) {
            let name = n.attribute("name");
            let table = match n.tag_name().name() {
                "element" => &mut c.elements,
                "complexType" => &mut c.complex_types,
                "simpleType" => &mut c.simple_types,
                "group" => &mut c.groups,
                "attributeGroup" => &mut c.attr_groups,
                "attribute" => &mut c.attributes,
                "import" | "include" | "redefine" | "override" => bail!(
                    "xs:{} is not supported: inline all referenced schemas into one document",
                    n.tag_name().name()
                ),
                "notation" | "defaultOpenContent" => {
                    // validate_supported_schema normally catches these; keep
                    // this branch defensive for future callers of Compiler.
                    bail!("xs:{} is not supported", n.tag_name().name())
                }
                other => bail!("unexpected top-level schema component xs:{other}"),
            };
            let name = name
                .ok_or_else(|| anyhow!("top-level xs:{} requires a name", n.tag_name().name()))?;
            if table.insert(name, n).is_some() {
                bail!("duplicate top-level xs:{} named {name:?}", n.tag_name().name());
            }
        }
        for &el in c.elements.values() {
            if let Some(head) = el.attribute("substitutionGroup") {
                for head in head.split_whitespace() {
                    c.substitutes.entry(local(head)).or_default().push(el);
                }
            }
        }
        Ok(c)
    }

    fn compile(&mut self, root_element: Option<&str>) -> Result<String> {
        let roots: Vec<Node<'a, 'i>> = match root_element {
            Some(name) => {
                let el = *self
                    .elements
                    .get(name)
                    .ok_or_else(|| anyhow!("root element {name:?} is not a global element"))?;
                vec![el]
            }
            None => {
                let mut els: Vec<_> = self
                    .elements
                    .values()
                    .copied()
                    .filter(|e| !xsd_bool(e.attribute("abstract")))
                    .collect();
                els.sort_by_key(|e| e.attribute("name"));
                els
            }
        };
        if roots.is_empty() {
            bail!("schema declares no instantiable global element");
        }
        let mut alts = Vec::new();
        for el in roots {
            alts.push(self.element_rule(el, true, true)?);
        }
        let mut ns = String::new();
        if let Some(tns) = self.tns {
            if self.elem_qualified {
                ns.push_str(&format!(" xmlns=\"{}\"", xml_escape(tns, Ctx::Attr)));
            }
            if self.needs_tns_prefix {
                ns.push_str(&format!(" xmlns:tns=\"{}\"", xml_escape(tns, Ctx::Attr)));
            }
        }
        if self.needs_xsi {
            ns.push_str(&format!(" xmlns:xsi=\"{XSI_NS}\""));
        }
        self.b
            .define("xml-nsdecl", &if ns.is_empty() { "\"\"".into() } else { string_literal(&ns) });
        let decl = "(\"<?xml version=\\\"1.0\\\" encoding=\\\"UTF-8\\\"?>\" xml-ws)?";
        let body = format!("{decl} xml-ws ({}) xml-ws", alts.join(" | "));
        Ok(std::mem::take(&mut self.b).finish(&body))
    }

    // ── Name resolution ────────────────────────────────────────────────

    /// Resolves a QName attribute value to (namespace, local name).
    fn resolve_qname(
        &self,
        ctx: Node<'a, 'i>,
        qname: &'a str,
    ) -> Result<(Option<&'a str>, &'a str)> {
        let (prefix, local) = match qname.split_once(':') {
            Some((p, l)) => (Some(p), l),
            None => (None, qname),
        };
        let ns = ctx.lookup_namespace_uri(prefix);
        if prefix.is_some() && ns.is_none() {
            bail!("undeclared namespace prefix in {qname:?}");
        }
        Ok((ns, local))
    }

    fn resolve_type(&self, ctx: Node<'a, 'i>, qname: &'a str) -> Result<TypeRef<'a, 'i>> {
        let (ns, name) = self.resolve_qname(ctx, qname)?;
        if ns == Some(XSD_NS) {
            if name == "anyType" {
                return Ok(TypeRef::Any);
            }
            if builtin::family(name).is_some() {
                return Ok(TypeRef::Simple(SimpleRef::Builtin(name)));
            }
            bail!("unknown built-in type xs:{name}");
        }
        if let Some(&n) = self.complex_types.get(name) {
            return Ok(TypeRef::Complex(n));
        }
        if let Some(&n) = self.simple_types.get(name) {
            return Ok(TypeRef::Simple(SimpleRef::Node(n)));
        }
        bail!("unknown type {qname:?}")
    }

    fn resolve_simple(&self, ctx: Node<'a, 'i>, qname: &'a str) -> Result<SimpleRef<'a, 'i>> {
        match self.resolve_type(ctx, qname)? {
            TypeRef::Simple(s) => Ok(s),
            TypeRef::Any => Ok(SimpleRef::Builtin("anySimpleType")),
            TypeRef::Complex(_) => {
                bail!("{qname:?} is a complex type where a simple type is required")
            }
        }
    }

    fn lookup<'m>(
        table: &'m HashMap<&'a str, Node<'a, 'i>>,
        kind: &str,
        qname: &str,
    ) -> Result<Node<'a, 'i>> {
        table.get(local(qname)).copied().ok_or_else(|| anyhow!("unknown {kind} {qname:?}"))
    }

    // ── Elements ───────────────────────────────────────────────────────

    fn element_tag(&mut self, decl: Node<'a, 'i>, is_global: bool) -> Result<(String, bool)> {
        let name = decl.attribute("name").ok_or_else(|| anyhow!("xs:element requires a name"))?;
        let qualified = is_global
            || match decl.attribute("form") {
                Some(f) => f == "qualified",
                None => self.elem_qualified,
            };
        // In default-namespace mode, an unqualified local element must reset
        // the default namespace to be in no namespace.
        let reset_ns = self.tns.is_some() && self.elem_qualified && !qualified;
        let tag = if qualified && self.tns.is_some() && !self.elem_qualified {
            self.needs_tns_prefix = true;
            format!("tns:{name}")
        } else {
            name.to_string()
        };
        Ok((tag, reset_ns))
    }

    /// Rule for an element particle (`<xs:element ref=…/>` or a local
    /// declaration), including substitution group members.
    fn element_particle(&mut self, n: Node<'a, 'i>) -> Result<String> {
        if let Some(r) = n.attribute("ref") {
            let decl = Self::lookup(&self.elements, "element", r)?;
            return self.substitution_rule(decl);
        }
        self.element_rule(n, false, false)
    }

    fn substitution_rule(&mut self, head: Node<'a, 'i>) -> Result<String> {
        if let Some(r) = self.subst_memo.get(&head.id()) {
            return Ok(r.clone());
        }
        let mut members = Vec::new();
        let mut stack = vec![head];
        let mut seen = std::collections::HashSet::new();
        while let Some(el) = stack.pop() {
            if !seen.insert(el.id()) {
                continue;
            }
            if !xsd_bool(el.attribute("abstract")) {
                members.push(el);
            }
            if let Some(name) = el.attribute("name") {
                stack.extend(self.substitutes.get(name).into_iter().flatten().copied());
            }
        }
        if members.is_empty() {
            bail!(
                "abstract element {:?} has no substitution group members",
                head.attribute("name").unwrap_or("?")
            );
        }
        members.sort_by_key(|e| e.attribute("name"));
        let mut alts = Vec::new();
        for m in members {
            alts.push(self.element_rule(m, true, false)?);
        }
        let rule = if alts.len() == 1 {
            alts.pop().unwrap()
        } else {
            self.b.intern("subst", alts.join(" | "))
        };
        self.subst_memo.insert(head.id(), rule.clone());
        Ok(rule)
    }

    fn element_rule(
        &mut self,
        decl: Node<'a, 'i>,
        is_global: bool,
        is_root: bool,
    ) -> Result<String> {
        if let Some(r) = self.elem_memo.get(&(decl.id(), is_root)) {
            return Ok(r.clone());
        }
        let (tag, reset_ns) = self.element_tag(decl, is_global)?;
        let rule = self.b.reserve(&format!("el-{}", decl.attribute("name").unwrap_or("e")));
        self.elem_memo.insert((decl.id(), is_root), rule.clone());

        let info = self.element_type_info(decl)?;
        let mut start = format!("\"<\" {}", string_literal(&tag));
        if is_root {
            start.push_str(" xml-nsdecl");
        }
        if reset_ns {
            start.push_str(" \" xmlns=\\\"\\\"\"");
        }
        let attrs = self.attrs_expr(&info.attrs);
        let close = format!("\"</\" {} xml-ws \">\"", string_literal(&tag));
        let sep = if info.mixed { "xml-text" } else { "xml-ws" };
        // `<x/>` is equivalent to `<x></x>` and allowed when empty content is valid.
        let full = match &info.content {
            Content::Empty if info.mixed => format!("xml-ws (\"/>\" | \">\" xml-text {close})"),
            Content::Empty => format!("xml-ws (\"/>\" | \">\" {close})"),
            Content::Simple(r, nullable) => {
                let open = format!("\">\" {r} {close}");
                if *nullable {
                    format!("xml-ws (\"/>\" | {open})")
                } else {
                    format!("xml-ws {open}")
                }
            }
            Content::Particle(p, nullable) => {
                let open = format!("\">\" {p} {sep} {close}");
                if *nullable {
                    format!("xml-ws (\"/>\" | {open})")
                } else {
                    format!("xml-ws {open}")
                }
            }
        };
        let mut body = format!("{start} {attrs} ({full}");
        if xsd_bool(decl.attribute("nillable")) {
            self.needs_xsi = true;
            body.push_str(" | \" xsi:nil=\\\"true\\\"\" xml-ws \"/>\"");
        }
        body.push(')');
        self.b.define(&rule, &body);
        Ok(rule)
    }

    fn element_type_info(&mut self, decl: Node<'a, 'i>) -> Result<ComplexInfo> {
        let ty = if let Some(t) = decl.attribute("type") {
            self.resolve_type(decl, t)?
        } else if let Some(ct) = child(decl, "complexType") {
            TypeRef::Complex(ct)
        } else if let Some(st) = child(decl, "simpleType") {
            TypeRef::Simple(SimpleRef::Node(st))
        } else if let Some(head) = decl.attribute("substitutionGroup") {
            // Members default to the head's type.
            let head = Self::lookup(
                &self.elements,
                "element",
                head.split_whitespace().next().unwrap_or(head),
            )?;
            return self.element_type_info(head);
        } else {
            TypeRef::Any
        };
        let mut info = match ty {
            TypeRef::Any => ComplexInfo { attrs: vec![], content: Content::Empty, mixed: true },
            TypeRef::Simple(s) => {
                let r = self.simple_rule(s, Ctx::Text)?;
                let nullable = self.simple_nullable(s)?;
                ComplexInfo { attrs: vec![], content: Content::Simple(r, nullable), mixed: false }
            }
            TypeRef::Complex(ct) => self.complex_info(ct)?,
        };
        if let Some(fixed) = decl.attribute("fixed") {
            let lit = string_literal(&xml_escape(fixed, Ctx::Text));
            info.content = Content::Simple(lit, fixed.is_empty());
            info.mixed = false;
        }
        Ok(info)
    }

    // ── Complex types ──────────────────────────────────────────────────

    fn complex_info(&mut self, ct: Node<'a, 'i>) -> Result<ComplexInfo> {
        if let Some(info) = self.complex_memo.get(&ct.id()) {
            return Ok(info.clone());
        }
        let mixed = xsd_bool(ct.attribute("mixed"));
        let info = if let Some(sc) = child(ct, "simpleContent") {
            self.simple_content(sc)?
        } else if let Some(cc) = child(ct, "complexContent") {
            let mixed = mixed || xsd_bool(cc.attribute("mixed"));
            let mut info = self.complex_content(cc)?;
            info.mixed |= mixed;
            info
        } else {
            let sep = if mixed { "xml-text" } else { "xml-ws" };
            let content = match self.model_group_of(ct)? {
                Some(p) => Content::Particle(self.particle(p, sep)?, self.nullable(p)?),
                None => Content::Empty,
            };
            ComplexInfo { attrs: self.attributes_of(ct)?, content, mixed }
        };
        self.complex_memo.insert(ct.id(), info.clone());
        Ok(info)
    }

    /// The single model-group child (sequence/choice/all/group) of `n`.
    fn model_group_of(&self, n: Node<'a, 'i>) -> Result<Option<Node<'a, 'i>>> {
        Ok(xsd_children(n)
            .find(|c| matches!(c.tag_name().name(), "sequence" | "choice" | "all" | "group")))
    }

    fn base_complex(&mut self, deriv: Node<'a, 'i>) -> Result<ComplexInfo> {
        let base = deriv.attribute("base").ok_or_else(|| anyhow!("derivation requires a base"))?;
        Ok(match self.resolve_type(deriv, base)? {
            TypeRef::Any => ComplexInfo { attrs: vec![], content: Content::Empty, mixed: false },
            TypeRef::Complex(n) => self.complex_info(n)?,
            TypeRef::Simple(s) => {
                let r = self.simple_rule(s, Ctx::Text)?;
                let nullable = self.simple_nullable(s)?;
                ComplexInfo { attrs: vec![], content: Content::Simple(r, nullable), mixed: false }
            }
        })
    }

    fn complex_content(&mut self, cc: Node<'a, 'i>) -> Result<ComplexInfo> {
        let mixed = xsd_bool(cc.attribute("mixed"));
        let sep = if mixed { "xml-text" } else { "xml-ws" };
        if let Some(ext) = child(cc, "extension") {
            let base = self.base_complex(ext)?;
            let own = match self.model_group_of(ext)? {
                Some(p) => Some((
                    self.particle(p, if base.mixed { "xml-text" } else { sep })?,
                    self.nullable(p)?,
                )),
                None => None,
            };
            let content = match (base.content, own) {
                (c, None) => c,
                (Content::Empty, Some((p, n))) => Content::Particle(p, n),
                (Content::Particle(b, bn), Some((p, n))) => {
                    Content::Particle(format!("{b} {p}"), bn && n)
                }
                (Content::Simple(..), Some(_)) => {
                    bail!("complexContent extension cannot add elements to a simple-content type")
                }
            };
            let mut attrs = base.attrs;
            merge_attrs(&mut attrs, self.attributes_of(ext)?, &[]);
            Ok(ComplexInfo { attrs, content, mixed: base.mixed || mixed })
        } else if let Some(res) = child(cc, "restriction") {
            let base = self.base_complex(res)?;
            let content = match self.model_group_of(res)? {
                Some(p) => Content::Particle(self.particle(p, sep)?, self.nullable(p)?),
                None => Content::Empty,
            };
            let mut attrs = base.attrs;
            let prohibited = prohibited_names(res);
            merge_attrs(&mut attrs, self.attributes_of(res)?, &prohibited);
            Ok(ComplexInfo { attrs, content, mixed })
        } else {
            bail!("xs:complexContent requires xs:extension or xs:restriction")
        }
    }

    fn simple_content(&mut self, sc: Node<'a, 'i>) -> Result<ComplexInfo> {
        if let Some(ext) = child(sc, "extension") {
            let base = self.base_complex(ext)?;
            let content = match base.content {
                Content::Simple(r, n) => Content::Simple(r, n),
                _ => bail!("simpleContent extension base must have simple content"),
            };
            let mut attrs = base.attrs;
            merge_attrs(&mut attrs, self.attributes_of(ext)?, &[]);
            Ok(ComplexInfo { attrs, content, mixed: false })
        } else if let Some(res) = child(sc, "restriction") {
            let base = self.base_complex(res)?;
            // Facets restrict the base's simple type.
            let content = if has_facets(res) || child(res, "simpleType").is_some() {
                let base_simple = self.simple_content_base(res)?;
                let rule = self.restricted_rule(res, base_simple, Ctx::Text)?;
                Content::Simple(rule, self.restriction_nullable(res, base_simple)?)
            } else {
                base.content
            };
            let mut attrs = base.attrs;
            let prohibited = prohibited_names(res);
            merge_attrs(&mut attrs, self.attributes_of(res)?, &prohibited);
            Ok(ComplexInfo { attrs, content, mixed: false })
        } else {
            bail!("xs:simpleContent requires xs:extension or xs:restriction")
        }
    }

    /// The simple type underlying a simpleContent restriction's base.
    fn simple_content_base(&mut self, res: Node<'a, 'i>) -> Result<SimpleRef<'a, 'i>> {
        if let Some(st) = child(res, "simpleType") {
            return Ok(SimpleRef::Node(st));
        }
        let mut base =
            res.attribute("base").ok_or_else(|| anyhow!("restriction requires a base"))?;
        let mut ctx = res;
        loop {
            match self.resolve_type(ctx, base)? {
                TypeRef::Simple(s) => return Ok(s),
                TypeRef::Any => return Ok(SimpleRef::Builtin("anySimpleType")),
                TypeRef::Complex(ct) => {
                    let sc = child(ct, "simpleContent").ok_or_else(|| {
                        anyhow!("simpleContent base {base:?} has no simple content")
                    })?;
                    let d = child(sc, "extension")
                        .or_else(|| child(sc, "restriction"))
                        .ok_or_else(|| anyhow!("malformed simpleContent in {base:?}"))?;
                    base =
                        d.attribute("base").ok_or_else(|| anyhow!("derivation requires a base"))?;
                    ctx = d;
                }
            }
        }
    }

    // ── Particles ──────────────────────────────────────────────────────

    fn particle(&mut self, n: Node<'a, 'i>, sep: &str) -> Result<String> {
        let (min, max) = occurs(&n)?;
        let inner = match n.tag_name().name() {
            "element" => {
                let r = self.element_particle(n)?;
                format!("{sep} {r}")
            }
            "sequence" => {
                let parts: Result<Vec<_>> =
                    xsd_children(n).map(|c| self.particle(c, sep)).collect();
                let parts = parts?;
                if parts.is_empty() { "\"\"".into() } else { format!("({})", parts.join(" ")) }
            }
            "choice" => {
                let parts: Result<Vec<_>> =
                    xsd_children(n).map(|c| self.particle(c, sep)).collect();
                let parts = parts?;
                if parts.is_empty() {
                    // An empty choice is unsatisfiable unless optional.
                    if min == 0 {
                        return Ok("\"\"".into());
                    }
                    bail!("empty xs:choice with minOccurs > 0 cannot be satisfied");
                }
                format!("({})", parts.join(" | "))
            }
            "all" => self.all_group(n, sep)?,
            "group" => {
                let r =
                    n.attribute("ref").ok_or_else(|| anyhow!("xs:group particle requires ref"))?;
                let g = Self::lookup(&self.groups, "group", r)?;
                let mg = self
                    .model_group_of(g)?
                    .ok_or_else(|| anyhow!("group {r:?} has no model group"))?;
                // Occurrence is on the reference; the inner group's own occurs is 1.
                self.particle_ignoring_occurs(mg, sep)?
            }
            "any" => self.any_particle(n, sep)?,
            other => bail!("unsupported particle xs:{other}"),
        };
        Ok(repeat(&inner, min, max))
    }

    fn particle_ignoring_occurs(&mut self, n: Node<'a, 'i>, sep: &str) -> Result<String> {
        let rule = self.b.reserve("grp");
        let saved_min = n.attribute("minOccurs");
        let saved_max = n.attribute("maxOccurs");
        if saved_min.is_some() || saved_max.is_some() {
            bail!("model groups inside xs:group must not carry minOccurs/maxOccurs");
        }
        let body = self.particle(n, sep)?;
        self.b.define(&rule, &body);
        Ok(rule)
    }

    /// Unordered `xs:all`: subset DP over the members so every permutation
    /// that includes all required members is accepted.
    fn all_group(&mut self, n: Node<'a, 'i>, sep: &str) -> Result<String> {
        let mut items = Vec::new();
        for c in xsd_children(n) {
            let (min, max) = occurs(&c)?;
            if max.is_some_and(|m| m > 1) || max.is_none() {
                bail!("xs:all members must have maxOccurs <= 1 (XSD 1.0)");
            }
            if max == Some(0) {
                continue;
            }
            let r = match c.tag_name().name() {
                "element" => format!("{sep} {}", self.element_particle(c)?),
                other => bail!("xs:all may only contain xs:element, found xs:{other}"),
            };
            items.push((r, min == 1));
        }
        if items.is_empty() {
            return Ok("\"\"".into());
        }
        if items.len() > MAX_EXACT_ALL {
            bail!(
                "xs:all with {} members exceeds the exact grammar limit of {MAX_EXACT_ALL}",
                items.len()
            );
        }
        let full = (1u32 << items.len()) - 1;
        let prefix = self.b.reserve("all");
        let mut names = HashMap::new();
        for mask in 0..=full {
            names.insert(mask, format!("{prefix}-{mask}"));
        }
        for mask in 0..=full {
            let mut alts = Vec::new();
            let mut any_required = false;
            for (i, (r, req)) in items.iter().enumerate() {
                if mask & (1 << i) != 0 {
                    any_required |= *req;
                    alts.push(format!("{r} {}", names[&(mask & !(1 << i))]));
                }
            }
            if !any_required {
                alts.push("\"\"".into());
            }
            self.b.define(&names[&mask], &alts.join(" | "));
        }
        Ok(names[&full].clone())
    }

    fn any_particle(&mut self, n: Node<'a, 'i>, sep: &str) -> Result<String> {
        let ns = n.attribute("namespace").unwrap_or("##any");
        if ns.split_whitespace().any(|t| t == "##other") {
            bail!("xs:any namespace ##other is not supported safely");
        }
        if n.attribute("processContents").is_some_and(|p| p != "strict") {
            bail!("xs:any processContents must be strict");
        }
        let allows_schema = ns.split_whitespace().any(|t| match t {
            "##any" => true,
            "##targetNamespace" => true,
            "##local" => self.tns.is_none(),
            "##other" => false,
            uri => Some(uri) == self.tns,
        });
        let mut els: Vec<_> = self
            .elements
            .values()
            .copied()
            .filter(|e| !xsd_bool(e.attribute("abstract")))
            .collect();
        els.sort_by_key(|e| e.attribute("name"));
        if !allows_schema || els.is_empty() {
            let (min, _) = occurs(&n)?;
            if min == 0 {
                return Ok("\"\"".into());
            }
            bail!("xs:any with namespace {ns:?} requires elements this schema does not declare");
        }
        let mut alts = Vec::new();
        for e in els {
            alts.push(self.element_rule(e, true, false)?);
        }
        Ok(format!("{sep} ({})", alts.join(" | ")))
    }

    /// Whether a particle can match zero child elements.
    fn nullable(&self, n: Node<'a, 'i>) -> Result<bool> {
        let (min, _) = occurs(&n)?;
        if min == 0 {
            return Ok(true);
        }
        Ok(match n.tag_name().name() {
            "element" | "any" => false,
            "sequence" | "all" => {
                let mut all = true;
                for c in xsd_children(n) {
                    all &= self.nullable(c)?;
                }
                all
            }
            "choice" => {
                let mut any = false;
                for c in xsd_children(n) {
                    any |= self.nullable(c)?;
                }
                any
            }
            "group" => {
                let r =
                    n.attribute("ref").ok_or_else(|| anyhow!("xs:group particle requires ref"))?;
                let g = Self::lookup(&self.groups, "group", r)?;
                match self.model_group_of(g)? {
                    Some(mg) => self.nullable(mg)?,
                    None => true,
                }
            }
            _ => false,
        })
    }

    /// Whether the empty string is a valid lexical value of a simple type
    /// (conservative: `false` when unsure, which only disables `<x/>`).
    fn simple_nullable(&self, s: SimpleRef<'a, 'i>) -> Result<bool> {
        match s {
            SimpleRef::Builtin(name) => Ok(matches!(
                name,
                "string"
                    | "normalizedString"
                    | "token"
                    | "anyURI"
                    | "anySimpleType"
                    | "anyAtomicType"
                    | "hexBinary"
                    | "base64Binary"
            )),
            SimpleRef::Node(n) => {
                if let Some(res) = child(n, "restriction") {
                    let base = match res.attribute("base") {
                        Some(b) => self.resolve_simple(res, b)?,
                        None => match child(res, "simpleType") {
                            Some(st) => SimpleRef::Node(st),
                            None => return Ok(false),
                        },
                    };
                    self.restriction_nullable(res, base)
                } else if let Some(list) = child(n, "list") {
                    let _ = list;
                    // The lexical space of every XSD list includes the empty
                    // list (unless a length facet subsequently excludes it).
                    Ok(true)
                } else if let Some(union) = child(n, "union") {
                    for t in union.attribute("memberTypes").unwrap_or("").split_whitespace() {
                        if self.simple_nullable(self.resolve_simple(union, t)?)? {
                            return Ok(true);
                        }
                    }
                    for st in xsd_children(union).filter(|c| is_xsd(c, "simpleType")) {
                        if self.simple_nullable(SimpleRef::Node(st))? {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                } else {
                    Ok(false)
                }
            }
        }
    }

    fn restriction_nullable(&self, res: Node<'a, 'i>, base: SimpleRef<'a, 'i>) -> Result<bool> {
        let f = Facets::parse(res)?;
        if !f.enumeration.is_empty() {
            return Ok(f.enumeration.iter().any(String::is_empty));
        }
        if !f.patterns.is_empty() {
            // Not analysed; keep `<x/>` disabled for patterned values.
            return Ok(false);
        }
        if f.length_range()?.is_some_and(|(min, _)| min > 0) {
            return Ok(false);
        }
        self.simple_nullable(base)
    }

    // ── Attributes ─────────────────────────────────────────────────────

    fn attributes_of(&mut self, n: Node<'a, 'i>) -> Result<Vec<AttrInfo>> {
        let mut out = Vec::new();
        for c in xsd_children(n) {
            match c.tag_name().name() {
                "attribute" => {
                    if let Some(a) = self.attribute(c)? {
                        merge_attrs(&mut out, vec![a], &[]);
                    }
                }
                "attributeGroup" => {
                    let r = c
                        .attribute("ref")
                        .ok_or_else(|| anyhow!("xs:attributeGroup reference requires ref"))?;
                    let g = Self::lookup(&self.attr_groups, "attributeGroup", r)?;
                    let inner = self.attributes_of(g)?;
                    merge_attrs(&mut out, inner, &[]);
                }
                _ => {}
            }
        }
        Ok(out)
    }

    fn attribute(&mut self, n: Node<'a, 'i>) -> Result<Option<AttrInfo>> {
        let usage = n.attribute("use").unwrap_or("optional");
        if usage == "prohibited" {
            return Ok(None);
        }
        let (decl, name, qualified) = if let Some(r) = n.attribute("ref") {
            let (ns, l) = self.resolve_qname(n, r)?;
            if ns == Some("http://www.w3.org/XML/1998/namespace") {
                // xml:lang, xml:space, ... are always available.
                let value = self.simple_rule(SimpleRef::Builtin("string"), Ctx::Attr)?;
                return Ok(Some(AttrInfo {
                    name: format!("xml:{l}"),
                    required: usage == "required",
                    value_rule: value,
                }));
            }
            let d = Self::lookup(&self.attributes, "attribute", r)?;
            (d, l, true)
        } else {
            let name =
                n.attribute("name").ok_or_else(|| anyhow!("xs:attribute requires a name"))?;
            let qualified = match n.attribute("form") {
                Some(f) => f == "qualified",
                None => self.attr_qualified,
            };
            (n, name, qualified)
        };
        let full_name = if qualified && self.tns.is_some() {
            self.needs_tns_prefix = true;
            format!("tns:{name}")
        } else {
            name.to_string()
        };
        let fixed = n.attribute("fixed").or_else(|| decl.attribute("fixed"));
        let value_rule = if let Some(f) = fixed {
            string_literal(&xml_escape(f, Ctx::Attr))
        } else if let Some(t) = decl.attribute("type") {
            let s = self.resolve_simple(decl, t)?;
            self.simple_rule(s, Ctx::Attr)?
        } else if let Some(st) = child(decl, "simpleType") {
            self.simple_rule(SimpleRef::Node(st), Ctx::Attr)?
        } else {
            self.simple_rule(SimpleRef::Builtin("anySimpleType"), Ctx::Attr)?
        };
        Ok(Some(AttrInfo { name: full_name, required: usage == "required", value_rule }))
    }

    fn attrs_expr(&mut self, attrs: &[AttrInfo]) -> String {
        if attrs.is_empty() {
            return "\"\"".into();
        }
        let parts: Vec<String> = attrs
            .iter()
            .map(|a| {
                let one = format!(
                    "xml-ws1 {} \"=\\\"\" {} \"\\\"\"",
                    string_literal(&a.name),
                    a.value_rule
                );
                if a.required { one } else { format!("({one})?") }
            })
            .collect();
        self.b.intern("attrs", parts.join(" "))
    }

    // ── Simple types ───────────────────────────────────────────────────

    fn simple_rule(&mut self, s: SimpleRef<'a, 'i>, ctx: Ctx) -> Result<String> {
        match s {
            SimpleRef::Builtin(name) => builtin::builtin_rule(&mut self.b, name, ctx)
                .ok_or_else(|| anyhow!("unknown built-in type xs:{name}")),
            SimpleRef::Node(n) => {
                if let Some(r) = self.simple_memo.get(&(n.id(), ctx)) {
                    return Ok(r.clone());
                }
                let rule = self.b.reserve(&format!(
                    "st-{}-{}",
                    n.attribute("name").unwrap_or("anon"),
                    ctx.suffix()
                ));
                self.simple_memo.insert((n.id(), ctx), rule.clone());
                let body =
                    if let Some(res) = child(n, "restriction") {
                        let base = if let Some(b) = res.attribute("base") {
                            self.resolve_simple(res, b)?
                        } else {
                            SimpleRef::Node(child(res, "simpleType").ok_or_else(|| {
                                anyhow!("restriction requires base or simpleType")
                            })?)
                        };
                        self.restricted_rule(res, base, ctx)?
                    } else if let Some(list) = child(n, "list") {
                        let item = if let Some(t) = list.attribute("itemType") {
                            self.resolve_simple(list, t)?
                        } else {
                            SimpleRef::Node(child(list, "simpleType").ok_or_else(|| {
                                anyhow!("xs:list requires itemType or simpleType")
                            })?)
                        };
                        let r = self.simple_rule(item, ctx)?;
                        format!("\"\" | {r} (\" \" {r})*")
                    } else if let Some(union) = child(n, "union") {
                        let mut alts = Vec::new();
                        for t in union.attribute("memberTypes").unwrap_or("").split_whitespace() {
                            let s = self.resolve_simple(union, t)?;
                            alts.push(self.simple_rule(s, ctx)?);
                        }
                        for st in xsd_children(union).filter(|c| is_xsd(c, "simpleType")) {
                            alts.push(self.simple_rule(SimpleRef::Node(st), ctx)?);
                        }
                        if alts.is_empty() {
                            bail!("xs:union has no member types");
                        }
                        alts.join(" | ")
                    } else {
                        bail!("xs:simpleType requires restriction, list or union");
                    };
                self.b.define(&rule, &body);
                Ok(rule)
            }
        }
    }

    /// Family and inherent integer bounds of a simple type.
    fn family_of(&self, s: SimpleRef<'a, 'i>) -> Result<(Family, Option<&'a str>)> {
        let mut cur = s;
        for _ in 0..64 {
            match cur {
                SimpleRef::Builtin(name) => {
                    return Ok((builtin::family(name).unwrap_or(Family::Other), Some(name)));
                }
                SimpleRef::Node(n) => {
                    if child(n, "list").is_some() {
                        return Ok((Family::List, None));
                    }
                    if child(n, "union").is_some() {
                        return Ok((Family::Other, None));
                    }
                    let res = child(n, "restriction").ok_or_else(|| {
                        anyhow!("xs:simpleType requires restriction, list or union")
                    })?;
                    cur =
                        match res.attribute("base") {
                            Some(b) => self.resolve_simple(res, b)?,
                            None => SimpleRef::Node(child(res, "simpleType").ok_or_else(|| {
                                anyhow!("restriction requires base or simpleType")
                            })?),
                        };
                }
            }
        }
        bail!("simple type derivation chain is too deep or circular")
    }

    /// Lexical rule for `base` restricted by the facets on `res`.
    fn restricted_rule(
        &mut self,
        res: Node<'a, 'i>,
        base: SimpleRef<'a, 'i>,
        ctx: Ctx,
    ) -> Result<String> {
        let facets = Facets::parse(res)?;
        let (family, builtin_name) = self.family_of(base)?;

        // A pattern is an intersection with the base lexical space in XSD.
        // We can represent that exactly for the string/token families, but
        // replacing a numeric/date base with the pattern alone would widen
        // the accepted language.  Reject such schemas instead of weakening
        // their constraint silently.
        if !facets.patterns.is_empty() {
            if !matches!(family, Family::String | Family::Token) {
                bail!("xs:pattern on {:?} types is not representable safely", family);
            }
            if let SimpleRef::Node(n) = base {
                if has_facets(n) {
                    bail!("xs:pattern over a restricted base is not representable safely");
                }
            }
        }
        if facets.length_range()?.is_some()
            && !matches!(family, Family::String | Family::Token | Family::HexBinary | Family::List)
        {
            bail!("length facets are unsupported for {:?} types", family);
        }
        if facets.total_digits.is_some() || facets.fraction_digits.is_some() {
            if !matches!(family, Family::Integer | Family::Decimal) {
                bail!("digit facets are unsupported for {:?} types", family);
            }
            if matches!(family, Family::Integer)
                && facets.fraction_digits.is_some_and(|digits| digits != 0)
            {
                bail!("fractionDigits greater than zero is invalid for integer types");
            }
        }
        if facets.has_range() && !matches!(family, Family::Integer) {
            // Decimal/date/time/float comparisons need value-aware arithmetic
            // that an EBNF lexical grammar cannot express exactly.  Integer
            // ranges are handled below with exact digit grammars.
            bail!("range facets are only supported exactly for integer types");
        }
        if !facets.enumeration.is_empty() {
            let alts: Vec<_> =
                facets.enumeration.iter().map(|v| string_literal(&xml_escape(v, ctx))).collect();
            return Ok(alts.join(" | "));
        }
        if !facets.patterns.is_empty() {
            let alts: Result<Vec<_>> = facets
                .patterns
                .iter()
                .map(|p| {
                    let e = xsd_pattern_to_ebnf(p)?;
                    if ctx == Ctx::Attr && p.contains('"') {
                        bail!("pattern {p:?} contains `\"`, which cannot appear unescaped in an attribute");
                    }
                    Ok(e)
                })
                .collect();
            return Ok(alts?.join(" | "));
        }
        let base_rule = self.simple_rule(base, ctx)?;
        match family {
            Family::Integer => {
                let (mut lo, mut hi) =
                    builtin_name.and_then(builtin::integer_bounds).unwrap_or((None, None));
                // Intersect with the base's own range facets.
                if let SimpleRef::Node(bn) = base {
                    let (blo, bhi) = self.integer_range_of(bn)?;
                    lo = max_opt(lo, blo);
                    hi = min_opt(hi, bhi);
                }
                lo = max_opt(lo, facets.int_lo()?);
                hi = min_opt(hi, facets.int_hi()?);
                if let Some(td) = facets.total_digits {
                    let cap = 10i128.checked_pow(td as u32).map(|v| v - 1);
                    hi = min_opt(hi, cap);
                    lo = max_opt(lo, cap.map(|c| -c));
                }
                if lo.zip(hi).is_some_and(|(l, h)| l > h) {
                    bail!("integer range facets are unsatisfiable");
                }
                Ok(builtin::int_range_rule(&mut self.b, lo, hi))
            }
            Family::Decimal => {
                let int_digits = match (facets.total_digits, facets.fraction_digits) {
                    (Some(t), Some(f)) => Some(t.saturating_sub(f).max(1)),
                    (Some(t), None) => Some(t),
                    _ => None,
                };
                let int_part = match int_digits {
                    Some(n) => format!("[0-9]{{1,{n}}}"),
                    None => "[0-9]+".into(),
                };
                let frac = match facets.fraction_digits {
                    Some(0) => String::new(),
                    Some(f) => format!(" (\".\" [0-9]{{1,{f}}})?"),
                    None => " (\".\" [0-9]+)?".into(),
                };
                let sign = match facets.decimal_sign() {
                    Some(true) => "",        // non-negative only
                    Some(false) => "\"-\" ", // negative only
                    None => "\"-\"? ",
                };
                let body = format!("{sign}{int_part}{frac}");
                if body == "\"-\"? [0-9]+ (\".\" [0-9]+)?" {
                    return Ok(base_rule);
                }
                Ok(self.b.intern("xs-dec", body))
            }
            Family::String | Family::Token => match facets.length_range()? {
                Some((min, max)) => Ok(builtin::length_rule(&mut self.b, ctx, min, max)),
                None => Ok(base_rule),
            },
            Family::HexBinary => match facets.length_range()? {
                Some((min, max)) => {
                    Ok(self.b.intern("xs-hexlen", repeat("[0-9a-fA-F]{2}", min, max)))
                }
                None => Ok(base_rule),
            },
            Family::List => match facets.length_range()? {
                Some((min, max)) => {
                    // Length counts list items: rewrite `item (" " item)*`.
                    let item = self.list_item_rule(base, ctx)?;
                    if min == 0 {
                        let rest =
                            repeat(&format!("\" \" {item}"), 0, max.map(|m| m.saturating_sub(1)));
                        let one = format!("{item} {rest}");
                        Ok(self.b.intern(
                            "xs-list",
                            if max == Some(0) { "\"\"".into() } else { format!("({one})?") },
                        ))
                    } else {
                        let rest = repeat(&format!("\" \" {item}"), min - 1, max.map(|m| m - 1));
                        Ok(self.b.intern("xs-list", format!("{item} {rest}")))
                    }
                }
                None => Ok(base_rule),
            },
            Family::Boolean | Family::Float | Family::Base64Binary | Family::Other => Ok(base_rule),
        }
    }

    fn list_item_rule(&mut self, list_type: SimpleRef<'a, 'i>, ctx: Ctx) -> Result<String> {
        let mut cur = list_type;
        for _ in 0..64 {
            match cur {
                SimpleRef::Builtin("IDREFS" | "ENTITIES") => {
                    return self.simple_rule(SimpleRef::Builtin("NCName"), ctx);
                }
                SimpleRef::Builtin("NMTOKENS") => {
                    return self.simple_rule(SimpleRef::Builtin("NMTOKEN"), ctx);
                }
                SimpleRef::Builtin(b) => bail!("xs:{b} is not a list type"),
                SimpleRef::Node(n) => {
                    if let Some(list) = child(n, "list") {
                        let item = match list.attribute("itemType") {
                            Some(t) => self.resolve_simple(list, t)?,
                            None => SimpleRef::Node(
                                child(list, "simpleType")
                                    .ok_or_else(|| anyhow!("xs:list requires itemType"))?,
                            ),
                        };
                        return self.simple_rule(item, ctx);
                    }
                    let res = child(n, "restriction").ok_or_else(|| anyhow!("not a list type"))?;
                    cur = match res.attribute("base") {
                        Some(b) => self.resolve_simple(res, b)?,
                        None => SimpleRef::Node(
                            child(res, "simpleType").ok_or_else(|| anyhow!("not a list type"))?,
                        ),
                    };
                }
            }
        }
        bail!("list type derivation chain is too deep or circular")
    }

    /// Accumulated integer range facets along a user-defined derivation chain.
    fn integer_range_of(&self, n: Node<'a, 'i>) -> Result<(Option<i128>, Option<i128>)> {
        let (mut lo, mut hi) = (None, None);
        let mut cur = Some(n);
        let mut depth = 0;
        while let Some(node) = cur {
            depth += 1;
            if depth > 64 {
                bail!("simple type derivation chain is too deep or circular");
            }
            let Some(res) = child(node, "restriction") else { break };
            let f = Facets::parse(res)?;
            lo = max_opt(lo, f.int_lo()?);
            hi = min_opt(hi, f.int_hi()?);
            cur = match res.attribute("base") {
                Some(b) => match self.resolve_simple(res, b)? {
                    SimpleRef::Node(n) => Some(n),
                    SimpleRef::Builtin(_) => None,
                },
                None => child(res, "simpleType"),
            };
        }
        Ok((lo, hi))
    }
}

fn max_opt(a: Option<i128>, b: Option<i128>) -> Option<i128> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, None) | (None, x) => x,
    }
}

fn min_opt(a: Option<i128>, b: Option<i128>) -> Option<i128> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (x, None) | (None, x) => x,
    }
}

/// Merges `new` attributes into `attrs` (same name overrides) and drops
/// `prohibited` names.
fn merge_attrs(attrs: &mut Vec<AttrInfo>, new: Vec<AttrInfo>, prohibited: &[String]) {
    attrs.retain(|a| {
        !prohibited.contains(&a.name) && !prohibited.contains(&local(&a.name).to_string())
    });
    for a in new {
        if let Some(existing) = attrs.iter_mut().find(|e| e.name == a.name) {
            *existing = a;
        } else {
            attrs.push(a);
        }
    }
}

fn prohibited_names(n: Node) -> Vec<String> {
    xsd_children(n)
        .filter(|c| is_xsd(c, "attribute") && c.attribute("use") == Some("prohibited"))
        .filter_map(|c| c.attribute("name").or(c.attribute("ref")).map(|s| local(s).to_string()))
        .collect()
}

fn has_facets(n: Node) -> bool {
    xsd_children(n).any(|c| {
        matches!(
            c.tag_name().name(),
            "enumeration"
                | "pattern"
                | "length"
                | "minLength"
                | "maxLength"
                | "minInclusive"
                | "maxInclusive"
                | "minExclusive"
                | "maxExclusive"
                | "totalDigits"
                | "fractionDigits"
        )
    })
}

#[derive(Default)]
struct Facets {
    enumeration: Vec<String>,
    patterns: Vec<String>,
    length: Option<u64>,
    min_length: Option<u64>,
    max_length: Option<u64>,
    min_inclusive: Option<String>,
    max_inclusive: Option<String>,
    min_exclusive: Option<String>,
    max_exclusive: Option<String>,
    total_digits: Option<u64>,
    fraction_digits: Option<u64>,
}

impl Facets {
    fn parse(res: Node) -> Result<Self> {
        let mut f = Facets::default();
        for c in xsd_children(res) {
            let v = || {
                c.attribute("value")
                    .ok_or_else(|| anyhow!("facet xs:{} requires a value", c.tag_name().name()))
            };
            let num = |s: &str| -> Result<u64> {
                s.trim().parse().with_context(|| format!("invalid facet value {s:?}"))
            };
            match c.tag_name().name() {
                "enumeration" => f.enumeration.push(v()?.to_string()),
                "pattern" => f.patterns.push(v()?.to_string()),
                "length" => f.length = Some(num(v()?)?),
                "minLength" => f.min_length = Some(num(v()?)?),
                "maxLength" => f.max_length = Some(num(v()?)?),
                "minInclusive" => f.min_inclusive = Some(v()?.trim().to_string()),
                "maxInclusive" => f.max_inclusive = Some(v()?.trim().to_string()),
                "minExclusive" => f.min_exclusive = Some(v()?.trim().to_string()),
                "maxExclusive" => f.max_exclusive = Some(v()?.trim().to_string()),
                "totalDigits" => f.total_digits = Some(num(v()?)?),
                "fractionDigits" => f.fraction_digits = Some(num(v()?)?),
                "whiteSpace" | "assertion" | "explicitTimezone" => {}
                _ => {}
            }
        }
        Ok(f)
    }

    fn length_range(&self) -> Result<Option<(u64, Option<u64>)>> {
        if let Some(l) = self.length {
            return Ok(Some((l, Some(l))));
        }
        if self.min_length.is_none() && self.max_length.is_none() {
            return Ok(None);
        }
        let min = self.min_length.unwrap_or(0);
        if self.max_length.is_some_and(|m| m < min) {
            bail!("maxLength is smaller than minLength");
        }
        Ok(Some((min, self.max_length)))
    }

    fn has_range(&self) -> bool {
        self.min_inclusive.is_some()
            || self.max_inclusive.is_some()
            || self.min_exclusive.is_some()
            || self.max_exclusive.is_some()
    }

    fn parse_int(s: &str) -> Result<i128> {
        let s = s.strip_prefix('+').unwrap_or(s);
        // Accept decimal notation with a zero fraction, e.g. "10.0".
        let s = match s.split_once('.') {
            Some((i, f)) if f.bytes().all(|b| b == b'0') => i,
            Some(_) => bail!("non-integer range facet {s:?} on an integer type"),
            None => s,
        };
        s.parse().with_context(|| format!("invalid integer facet {s:?}"))
    }

    fn int_lo(&self) -> Result<Option<i128>> {
        let inc = self.min_inclusive.as_deref().map(Self::parse_int).transpose()?;
        let exc = self.min_exclusive.as_deref().map(Self::parse_int).transpose()?.map(|v| v + 1);
        Ok(max_opt(inc, exc))
    }

    fn int_hi(&self) -> Result<Option<i128>> {
        let inc = self.max_inclusive.as_deref().map(Self::parse_int).transpose()?;
        let exc = self.max_exclusive.as_deref().map(Self::parse_int).transpose()?.map(|v| v - 1);
        Ok(min_opt(inc, exc))
    }

    /// For decimals: `Some(true)` = only non-negative values allowed,
    /// `Some(false)` = only negative values allowed.
    fn decimal_sign(&self) -> Option<bool> {
        let neg = |s: &str| s.trim_start().starts_with('-');
        let is_zero =
            |s: &str| s.trim_start_matches(['-', '+']).chars().all(|c| c == '0' || c == '.');
        if let Some(lo) = self.min_inclusive.as_deref().or(self.min_exclusive.as_deref()) {
            if !neg(lo) || is_zero(lo) {
                return Some(true);
            }
        }
        if let Some(hi) = self.max_exclusive.as_deref() {
            if neg(hi) || is_zero(hi) {
                return Some(false);
            }
        }
        if let Some(hi) = self.max_inclusive.as_deref() {
            if neg(hi) && !is_zero(hi) {
                return Some(false);
            }
        }
        None
    }
}
