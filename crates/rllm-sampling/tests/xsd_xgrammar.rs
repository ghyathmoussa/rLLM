//! End-to-end XSD checks: compile XSD → EBNF, load it into XGrammar, and
//! verify valid instance documents are accepted and invalid ones rejected.
#![cfg(feature = "structured-outputs")]

use rllm_sampling::xsd::xsd_to_ebnf;
use xgrammar::{Grammar, GrammarCompiler, GrammarMatcher, TokenizerInfo};

const TOKENIZER: &str =
    r#"{"model":{"type":"WordLevel","vocab":{"a":0,"<eos>":1},"unk_token":"a"}}"#;

struct Checker {
    compiled: xgrammar::CompiledGrammar,
    ebnf: String,
}

impl Checker {
    fn new(xsd: &str, root: Option<&str>) -> Self {
        let ebnf = xsd_to_ebnf(xsd, root).expect("XSD compiles");
        let grammar = Grammar::from_ebnf(&ebnf, None)
            .unwrap_or_else(|e| panic!("XGrammar rejected generated EBNF: {e}\n{ebnf}"));
        let info = TokenizerInfo::from_backend_str(TOKENIZER, Some(2), vec![1]).unwrap();
        let compiled = GrammarCompiler::new(&info).compile_grammar(&grammar).unwrap();
        Self { compiled, ebnf }
    }

    fn accepts(&self, doc: &str) -> bool {
        let mut m = GrammarMatcher::with(&self.compiled, None, Some(false), None);
        m.accept_string(doc, None) && m.is_completed()
    }

    fn ok(&self, doc: &str) {
        assert!(self.accepts(doc), "expected ACCEPT:\n{doc}\n--- grammar ---\n{}", self.ebnf);
    }

    fn bad(&self, doc: &str) {
        assert!(!self.accepts(doc), "expected REJECT:\n{doc}\n--- grammar ---\n{}", self.ebnf);
    }
}

const PO: &str = r#"<?xml version="1.0"?>
<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <xs:element name="purchaseOrder" type="PurchaseOrderType"/>
  <xs:element name="comment" type="xs:string"/>
  <xs:complexType name="PurchaseOrderType">
    <xs:sequence>
      <xs:element name="shipTo" type="USAddress"/>
      <xs:element ref="comment" minOccurs="0"/>
      <xs:element name="items" type="Items"/>
    </xs:sequence>
    <xs:attribute name="orderDate" type="xs:date"/>
  </xs:complexType>
  <xs:complexType name="USAddress">
    <xs:sequence>
      <xs:element name="name" type="xs:string"/>
      <xs:element name="zip" type="xs:decimal"/>
    </xs:sequence>
    <xs:attribute name="country" type="xs:NMTOKEN" fixed="US"/>
  </xs:complexType>
  <xs:complexType name="Items">
    <xs:sequence>
      <xs:element name="item" minOccurs="0" maxOccurs="unbounded">
        <xs:complexType>
          <xs:sequence>
            <xs:element name="productName" type="xs:string"/>
            <xs:element name="quantity">
              <xs:simpleType>
                <xs:restriction base="xs:positiveInteger">
                  <xs:maxExclusive value="100"/>
                </xs:restriction>
              </xs:simpleType>
            </xs:element>
            <xs:element name="USPrice" type="xs:decimal"/>
            <xs:element ref="comment" minOccurs="0"/>
          </xs:sequence>
          <xs:attribute name="partNum" type="SKU" use="required"/>
        </xs:complexType>
      </xs:element>
    </xs:sequence>
  </xs:complexType>
  <xs:simpleType name="SKU">
    <xs:restriction base="xs:string">
      <xs:pattern value="\d{3}-[A-Z]{2}"/>
    </xs:restriction>
  </xs:simpleType>
</xs:schema>"#;

#[test]
fn purchase_order_schema() {
    let c = Checker::new(PO, Some("purchaseOrder"));
    c.ok(r#"<purchaseOrder orderDate="1999-10-20"><shipTo country="US"><name>Alice &amp; Bob</name><zip>90952</zip></shipTo><items><item partNum="872-AA"><productName>Lawnmower</productName><quantity>1</quantity><USPrice>148.95</USPrice></item></items></purchaseOrder>"#);
    c.ok("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<purchaseOrder>\n  <shipTo>\n    <name>A</name>\n    <zip>1</zip>\n  </shipTo>\n  <comment>hi</comment>\n  <items/>\n</purchaseOrder>\n");
    // quantity must be < 100
    c.bad(r#"<purchaseOrder><shipTo><name>A</name><zip>1</zip></shipTo><items><item partNum="872-AA"><productName>x</productName><quantity>100</quantity><USPrice>1</USPrice></item></items></purchaseOrder>"#);
    // quantity must be positive
    c.bad(r#"<purchaseOrder><shipTo><name>A</name><zip>1</zip></shipTo><items><item partNum="872-AA"><productName>x</productName><quantity>0</quantity><USPrice>1</USPrice></item></items></purchaseOrder>"#);
    // bad SKU pattern
    c.bad(r#"<purchaseOrder><shipTo><name>A</name><zip>1</zip></shipTo><items><item partNum="87-AA"><productName>x</productName><quantity>1</quantity><USPrice>1</USPrice></item></items></purchaseOrder>"#);
    // missing required attribute
    c.bad(r#"<purchaseOrder><shipTo><name>A</name><zip>1</zip></shipTo><items><item><productName>x</productName><quantity>1</quantity><USPrice>1</USPrice></item></items></purchaseOrder>"#);
    // fixed attribute value
    c.bad(r#"<purchaseOrder><shipTo country="UK"><name>A</name><zip>1</zip></shipTo><items/></purchaseOrder>"#);
    // wrong order
    c.bad(r#"<purchaseOrder><items/><shipTo><name>A</name><zip>1</zip></shipTo></purchaseOrder>"#);
    // bad date
    c.bad(r#"<purchaseOrder orderDate="1999-13-20"><shipTo><name>A</name><zip>1</zip></shipTo><items/></purchaseOrder>"#);
    c.bad(r#"<purchaseOrder orderDate="1999-02-30"><shipTo><name>A</name><zip>1</zip></shipTo><items/></purchaseOrder>"#);
    c.bad(r#"<purchaseOrder orderDate="0000-01-01"><shipTo><name>A</name><zip>1</zip></shipTo><items/></purchaseOrder>"#);
    // unescaped ampersand / unclosed tag
    c.bad(
        r#"<purchaseOrder><shipTo><name>A & B</name><zip>1</zip></shipTo><items/></purchaseOrder>"#,
    );
    c.bad(r#"<purchaseOrder><shipTo><name>A</name><zip>1</zip></shipTo><items/>"#);
}

#[test]
fn choice_all_enum_list_union_nillable() {
    let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
      <xs:element name="r">
        <xs:complexType>
          <xs:sequence>
            <xs:choice>
              <xs:element name="a" type="xs:boolean"/>
              <xs:element name="b" type="xs:int"/>
            </xs:choice>
            <xs:element name="color" type="Color"/>
            <xs:element name="nums" type="IntList"/>
            <xs:element name="u" type="IntOrColor"/>
            <xs:element name="opt" type="xs:string" nillable="true"/>
            <xs:element name="props">
              <xs:complexType>
                <xs:all>
                  <xs:element name="x" type="xs:int"/>
                  <xs:element name="y" type="xs:int"/>
                  <xs:element name="z" type="xs:int" minOccurs="0"/>
                </xs:all>
              </xs:complexType>
            </xs:element>
          </xs:sequence>
        </xs:complexType>
      </xs:element>
      <xs:simpleType name="Color">
        <xs:restriction base="xs:string">
          <xs:enumeration value="red"/><xs:enumeration value="green"/>
        </xs:restriction>
      </xs:simpleType>
      <xs:simpleType name="IntList"><xs:list itemType="xs:unsignedByte"/></xs:simpleType>
      <xs:simpleType name="IntOrColor"><xs:union memberTypes="xs:int Color"/></xs:simpleType>
    </xs:schema>"#;
    let c = Checker::new(xsd, None);
    let doc = |head: &str, props: &str| {
        format!(
            "<r>{head}<color>red</color><nums>1 2 255</nums><u>green</u><opt xsi:nil=\"true\"/><props>{props}</props></r>"
        )
    };
    // xsi namespace must be declared on the root when nillable is used.
    let with_ns = |d: String| {
        d.replacen("<r>", "<r xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">", 1)
    };
    c.ok(&with_ns(doc("<a>true</a>", "<x>1</x><y>2</y>")));
    c.ok(&with_ns(doc("<b>-7</b>", "<y>2</y><z>3</z><x>1</x>")));
    c.bad(&with_ns(doc("<a>yes</a>", "<x>1</x><y>2</y>")));
    c.bad(&with_ns(doc("<a>true</a><b>1</b>", "<x>1</x><y>2</y>")));
    c.bad(&with_ns(doc("<a>true</a>", "<x>1</x>"))); // y required
    c.bad(&with_ns(doc("<a>true</a>", "<x>1</x><x>1</x><y>2</y>"))); // dup in all
    c.bad(&with_ns(doc("<a>true</a>", "<x>1</x><y>2</y>")).replace("red", "blue"));
    c.bad(&with_ns(doc("<a>true</a>", "<x>1</x><y>2</y>")).replace("1 2 255", "1 256"));
}

#[test]
fn derivation_groups_substitution_mixed_namespace() {
    let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
        xmlns:t="urn:test" targetNamespace="urn:test" elementFormDefault="qualified">
      <xs:element name="doc">
        <xs:complexType>
          <xs:sequence>
            <xs:element name="person" type="t:Employee"/>
            <xs:element ref="t:shape" maxOccurs="unbounded"/>
            <xs:element name="note" type="t:Note"/>
            <xs:element name="price" type="t:Price"/>
          </xs:sequence>
        </xs:complexType>
      </xs:element>
      <xs:complexType name="Person">
        <xs:sequence><xs:group ref="t:NameGroup"/></xs:sequence>
        <xs:attributeGroup ref="t:Common"/>
      </xs:complexType>
      <xs:complexType name="Employee">
        <xs:complexContent>
          <xs:extension base="t:Person">
            <xs:sequence><xs:element name="salary" type="xs:decimal"/></xs:sequence>
          </xs:extension>
        </xs:complexContent>
      </xs:complexType>
      <xs:group name="NameGroup">
        <xs:sequence>
          <xs:element name="first" type="xs:string"/>
          <xs:element name="last" type="xs:string"/>
        </xs:sequence>
      </xs:group>
      <xs:attributeGroup name="Common">
        <xs:attribute name="id" type="xs:ID" use="required"/>
      </xs:attributeGroup>
      <xs:element name="shape" abstract="true"/>
      <xs:element name="circle" substitutionGroup="t:shape" type="xs:double"/>
      <xs:element name="square" substitutionGroup="t:shape" type="xs:double"/>
      <xs:complexType name="Note" mixed="true">
        <xs:sequence><xs:element name="b" type="xs:string" minOccurs="0" maxOccurs="unbounded"/></xs:sequence>
      </xs:complexType>
      <xs:complexType name="Price">
        <xs:simpleContent>
          <xs:extension base="xs:decimal">
            <xs:attribute name="currency" use="required">
              <xs:simpleType>
                <xs:restriction base="xs:string"><xs:length value="3"/></xs:restriction>
              </xs:simpleType>
            </xs:attribute>
          </xs:extension>
        </xs:simpleContent>
      </xs:complexType>
    </xs:schema>"#;
    let c = Checker::new(xsd, Some("doc"));
    let good = r#"<doc xmlns="urn:test"><person id="p1"><first>A</first><last>B</last><salary>10.5</salary></person><circle>1.5</circle><square>2E3</square><note>Hello <b>bold</b> world</note><price currency="EUR">9.99</price></doc>"#;
    c.ok(good);
    c.bad(&good.replace(" xmlns=\"urn:test\"", "")); // namespace required
    c.bad(&good.replace("<salary>10.5</salary>", "")); // extension content
    c.bad(&good.replace(" id=\"p1\"", "")); // attributeGroup required attr
    c.bad(&good.replace("<circle>1.5</circle><square>2E3</square>", "<shape>1</shape>")); // abstract
    c.bad(&good.replace("EUR", "EURO")); // length facet
}

#[test]
fn unqualified_local_elements_with_prefix() {
    let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"
        targetNamespace="urn:x">
      <xs:element name="root">
        <xs:complexType><xs:sequence><xs:element name="child" type="xs:string"/></xs:sequence></xs:complexType>
      </xs:element>
    </xs:schema>"#;
    let c = Checker::new(xsd, None);
    c.ok(r#"<tns:root xmlns:tns="urn:x"><child>v</child></tns:root>"#);
    c.bad(r#"<root><child>v</child></root>"#);
}

#[test]
fn rejects_external_references() {
    let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
      <xs:include schemaLocation="other.xsd"/></xs:schema>"#;
    assert!(xsd_to_ebnf(xsd, None).is_err());
}

#[test]
fn rejects_unsupported_constraints_instead_of_dropping_them() {
    for component in [
        r#"<xs:key name="k"><xs:selector xpath="."/><xs:field xpath="@id"/></xs:key>"#,
        r#"<xs:anyAttribute processContents="skip"/>"#,
        r#"<xs:assert test="@id"/>"#,
        r#"<xs:restriction base="xs:string"><xs:whiteSpace value="collapse"/></xs:restriction>"#,
    ] {
        let xsd = format!(
            r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
              <xs:element name="r"><xs:complexType>{component}</xs:complexType></xs:element>
            </xs:schema>"#
        );
        assert!(xsd_to_ebnf(&xsd, None).is_err(), "component was silently accepted: {component}");
    }
}

#[test]
fn list_allows_empty_value_and_nillable_one_is_true() {
    let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
      <xs:element name="r"><xs:complexType><xs:sequence>
        <xs:element name="items"><xs:simpleType><xs:list itemType="xs:int"/></xs:simpleType></xs:element>
        <xs:element name="nil" type="xs:string" nillable="1"/>
      </xs:sequence></xs:complexType></xs:element>
    </xs:schema>"#;
    let c = Checker::new(xsd, None);
    c.ok(r#"<r xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><items/><nil xsi:nil="true"/></r>"#);
    c.ok(r#"<r xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><items>1 -2</items><nil>v</nil></r>"#);
}

#[test]
fn recursive_types() {
    let xsd = r#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
      <xs:element name="tree" type="Node"/>
      <xs:complexType name="Node">
        <xs:sequence><xs:element name="node" type="Node" minOccurs="0" maxOccurs="unbounded"/></xs:sequence>
        <xs:attribute name="v" type="xs:byte" use="required"/>
      </xs:complexType>
    </xs:schema>"#;
    let c = Checker::new(xsd, None);
    c.ok(r#"<tree v="1"><node v="-128"><node v="127"/></node><node v="0"></node></tree>"#);
    c.bad(r#"<tree v="1"><node v="128"/></tree>"#);
}

// ── JSON schema options (strict / whitespace) ──────────────────────────────

fn json_matcher(params: &rllm_core::request::StructuredOutputParams) -> GrammarMatcher {
    let schema = params.json_schema.as_ref().unwrap().to_string();
    let info = TokenizerInfo::from_backend_str(TOKENIZER, Some(2), vec![1]).unwrap();
    let compiled = GrammarCompiler::new(&info)
        .compile_json_schema(
            &schema,
            Some(!params.disable_any_whitespace),
            None,
            rllm_sampling::structured::json_separators(params),
            Some(params.json_strict()),
            None,
        )
        .unwrap();
    GrammarMatcher::with(&compiled, None, Some(false), None)
}

fn json_accepts(params: &rllm_core::request::StructuredOutputParams, doc: &str) -> bool {
    let mut m = json_matcher(params);
    m.accept_string(doc, None) && m.is_completed()
}

#[test]
fn json_strict_and_whitespace_options() {
    use rllm_core::request::StructuredOutputParams;
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"]
    });
    let base = StructuredOutputParams { json_schema: Some(schema), ..Default::default() };

    // Default (strict): extra properties rejected, whitespace allowed.
    assert!(json_accepts(&base, r#"{"a": 1}"#));
    assert!(!json_accepts(&base, r#"{"a": 1, "b": 2}"#));

    // strict=false: extra properties allowed.
    let lax = StructuredOutputParams { strict: Some(false), ..base.clone() };
    assert!(json_accepts(&lax, r#"{"a": 1, "b": 2}"#));

    // disable_additional_properties wins over strict=false.
    let forced = StructuredOutputParams { disable_additional_properties: true, ..lax.clone() };
    assert!(!json_accepts(&forced, r#"{"a": 1, "b": 2}"#));

    // disable_any_whitespace: compact only.
    let compact = StructuredOutputParams { disable_any_whitespace: true, ..base.clone() };
    assert!(json_accepts(&compact, r#"{"a":1}"#));
    assert!(!json_accepts(&compact, r#"{"a": 1}"#));
}
