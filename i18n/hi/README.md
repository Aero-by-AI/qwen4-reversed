[English](../../README.md) · [中文](../zh/README.md) · **हिन्दी** · [Español](../es/README.md) · [العربية](../ar/README.md) · [Português](../pt/README.md) · [Hrvatski](../hr/README.md) · [Български](../bg/README.md) · [Italiano](../it/README.md) · [Deutsch](../de/README.md)

<p align="center"><img src="../../banner.png" alt="Qwen4 Reversed: बीच से चीरकर खोला गया मॉडल, जिसमें embedding, PLE, Gated DeltaNet, sparse attention, MoE और LM head दिख रहे हैं" width="100%"></p>

# Qwen4 Reversed

**मैंने Qwen4-35B-A3B को पहले token से आखिरी logit तक खोल डाला।** हर tensor की computational भूमिका पता है, forward pass की equations लिखी हुई हैं, और जिन tokens की तुलना हुई उन पर दोबारा बनाया गया गणित वही bits देता है जो मॉडल को पहले से चला चुका एक engine देता है।

| | |
|---|---|
| **882 में से 882** | tensors पहचाने गए, 48,992,961,024 bytes |
| **11,593** | अंदरूनी modules सूचीबद्ध |
| **63,326,236** | गणना किए गए मानों की तुलना हुई, **0 अलग** |

**[Qwen4 exploded view](https://aero-by-ai.github.io/qwen4-reversed/i18n/hi/)**: Qwen4-35B-A3B का exploded view: 40 layers का tower, खोलकर अलग की गई एक layer, हर module का card उसकी equations और tensors के साथ, हर layer की संख्याएँ और 223 निष्कर्ष: मापे गए, validated, failed और अब भी खुले।

<a id="about-the-method"></a>

## विधि के बारे में: अन्वेषणात्मक प्रयोग

इस repository के अध्ययन और परीक्षण *अन्वेषणात्मक प्रयोग* (exploratory experimentation) से किए जाते हैं: वे तैयार सिद्धांत से नहीं, एक शुरुआती अवधारणा से शुरू होते हैं और प्रयोग जो दिखाते हैं उसी के पीछे चलते हैं। जिस manual में पहले से लिखा हो कि रास्ता कैसा है और कैसे काम करता है, उससे किसी बिल्कुल नई जगह नहीं पहुँचा जा सकता।

इसलिए वैज्ञानिक हिस्सों के बीच आपको कल्पनाशील नाम और उपमाएँ मिलेंगी, कभी-कभी ऐसी चीज़ों के लिए भी जिनका तकनीकी नाम पहले से है। यहाँ, उदाहरण के लिए, *चालू memory* Gated DeltaNet layers की वह state है जो धीरे-धीरे घटती जाती है। नाम दिखाता है कि विचार को कैसे खोजा गया। हर नतीजे का आधार उसके साथ लिखे माप, controls और सीमाएँ हैं।

## मुझे क्या मिला, और मैंने उसे कैसे जाँचा

### 1. Forward pass दोबारा बनाया गया है, जहाँ तुलना हुई वहाँ bit दर bit
[QWEN4.md](QWEN4.md) की equations embedding से logits तक forward pass को कवर करती हैं।

**जाँच:** मैंने शून्य से एक engine, [Demiurge](https://github.com/Aero-by-AI/demiurge), लिखा और उसी file पर gufo 0.42 के CPU reference code से उसकी तुलना की। 24 असली tokens, 63,326,236 मान, एक भी bit अलग नहीं।

### 2. हज़ारों में से चुने हुए 8 हिस्से हटाओ और 24 में से 11 prompts में जवाब बदल जाता है
यह method ऐसे modules की ओर इशारा करता है जिनका आखिरी शब्द पर वज़न random modules से ज़्यादा है।

**जाँच:** test के लिए अलग रखे गए 24 prompts में मैंने वे 8 modules हटाए जिन्हें मैंने चिह्नित किया था। जवाब 11 में बदल गया। 8 random modules हटाने पर 120 कोशिशों में से 2 में बदला।

### 3. मॉडल के पढ़ते समय 16 attention heads ज़्यादातर पुराने तथ्य वापस ले आते हैं
160 heads में से 16 heads को पुराना context वापस देने पर बातचीत के ज़्यादातर पुराने तथ्य वापस आ जाते हैं, जब मॉडल कोई दिया हुआ text पढ़ रहा होता है।

**जाँच:** मैंने पुराना context हर head से छिपा दिया, फिर सिर्फ़ उन 16 को वापस दिया। सही तथ्य वाले tokens 42.1% से 85.5% पर पहुँच गए। उन्हीं layers से चुने गए 16 heads के 3 random समूहों में से सबसे अच्छा 66.9% तक पहुँचा।

### 4. Median head में चालू memory लगभग 12 tokens में आधी रह जाती है
40 में से 30 layers ऐसी memory रखती हैं जो क्षय होती है। मापे गए readout में पुराने tokens ज़्यादातर बाकी 10 के attention से आते हैं।

**जाँच:** मैंने सभी 960 memory heads का क्षय weights से पढ़ा (median 20.8 tokens), फिर उसे 77 से 211 tokens के चार असली texts पर मापा (10.8 से 12.3)। Text पर भूलना उससे तेज़ है जितना सिर्फ़ weights बताते हैं।

### 5. एक matrix को शून्य करने से हर सही जवाब चला जाता है
`ple_key` PLE का key projection है; PLE एक lookup table है, जो सिर्फ़ एक layer में इस्तेमाल होती है।

**जाँच:** मैंने उसे शून्य कर दिया। सही जवाब 176 में से 96 से गिरकर 176 में से 0 रह गए। उसके बगल वाले projection `ple_value` को शून्य करने पर 16 बचे।

### 6. Layer 0 में आखिरी bit का धक्का 6 में से 1 prediction बदल देता है
layer 0 के मानों का आखिरी bit खिसकाओ, तो अगले token की 16% predictions बदल जाती हैं, 1,019 tokens के sequence पर।

**जाँच:** मैंने यही धक्का दस गहराइयों पर दोहराया (1,019 tokens; आखिरी दो 418 पर)। असर गहराई के साथ घटता है और आखिरी layer पर शून्य दर्ज होता है। experts का चुनाव स्थिर रखने पर उस run में यह लगभग 14 गुना घट जाता है: amplification का ज़्यादातर हिस्सा expert routing से आता है।

### 7. अंक output table में अपने अलग dimensions के साथ मेल खाते हैं
output vocabulary के weights में, 1 से 9 तक हर अंक अपने एक अलग dimension के साथ मेल खाता है। वही dimension `6`, `６` और `六百` (छह सौ) पर भी प्रतिक्रिया देता है।

**जाँच:** मैंने सभी 2,048 dimensions की तुलना एक random control से की। 774 खास tokens के लिए अलग से उभरते हैं। यह weights से पढ़ा गया है; मॉडल अंक लिखने के लिए उन dimensions का इस्तेमाल करता है या नहीं, यह जाँचा नहीं गया।

## Causal दावों के पीछे के नियम

1. **संयोग से तुलना करो।** मेरे चुने हुए हिस्सों को random चुने गए हिस्सों से बेहतर निकलना होगा।
2. **हटाओ और देखो।** कोई हिस्सा कारण तभी गिना जाता है जब उसे निकालने से जवाब या उसका margin बदले।
3. **किसी नई चीज़ पर परखो।** जिन 24 prompts ने 8 modules को परखा, उनका इस्तेमाल method बनाने में नहीं हुआ था।
4. **प्रकाशित करो।** नतीजों की tables यहाँ हैं (aggregated; हर prompt का हर नतीजा प्रकाशित नहीं है), और तुलना करने वाला engine सार्वजनिक है।

## बारीक शर्तें

- "वही bits" की जाँच 24 tokens पर हुई। attention indexer 2,052 से ही चालू होता है, इसलिए उस हिस्से की तुलना छोटे test models पर की गई।
- 85.5% तब मापा गया है जब मॉडल सही text पढ़ रहा होता है। खुलकर लिखते समय अकेले उन 16 heads को 36 में से 15 मिले; उन 16 को छोड़ बाकी सभी heads को 36 में से 34 मिले; सभी heads को साथ में 36 में से 36 मिले।
- 8 modules वाला test उन modules को कवर करता है जो आखिरी token पर काम करते हैं। पहले के tokens पर काम करने वाले 8 modules को हटाना random draws से बेहतर नहीं निकला।
- यह सब `Q8_0` GGUF file के लिए है। `Q8_0` variant का नाम है: उसके 882 tensors में से 424 Q8_0, 324 F32, 133 BF16 और 1 IQ4_NL हैं।

**अभी खुले सवाल:** 4 streams में से हर एक किस लिए है, `ple_key` इतना critical क्यों है, और सवाल से जवाब तक किसी तथ्य का पूरा रास्ता क्या है। गणना दोबारा बनाई जा चुकी है और ऊपर बताए गए paths पर जाँची गई है। हर हिस्से का अर्थ नहीं सुलझा है।

## अंदर क्या है

| Folder | सामग्री |
|---|---|
| [QWEN4.md](QWEN4.md) | पूरी architecture, equations और माप |
| [config](../../config), [tokenizer](../../tokenizer) | settings, सभी 882 tensors, vocabulary, chat template |
| [modules](../../modules) | 11,593 modules और हर प्रकार के tensor का काम |
| [weights](../../weights) | मूल router keys और decay parameters |
| [ssm](../../ssm) | Gated DeltaNet: हर head कैसे भूलता है |
| [attention](../../attention) | हर head क्या पढ़ता है और क्या वापस लाता है |
| [moe](../../moe) | 10,240 experts: weights, उपयोग और पसंदीदा tokens |
| [hyper_connections](../../hyper_connections) | पूरे मॉडल से गुज़रने वाली 4 streams |
| [lens](../../lens), [embeddings](../../embeddings) | जवाब कब पढ़ने लायक बनता है, और tokens कहाँ रहते हैं |
| [attribution](../../attribution), [numerics](../../numerics) | जवाब को कौन धकेलता है, और errors कैसे फैलती हैं |

## इस प्रोजेक्ट को support करें

मेरी lab, मेरे experiments और इन tools को बेहतर बनाने में मेरी मदद कीजिए। हर donation उपकरण, RAM और बिजली के बिल में जाता है।

[![PayPal से donate करें](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), सिर्फ़ Bitcoin network:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

0.000005 BTC से ज़्यादा भेजें: इससे छोटी रकम शायद credit न हो।

**USDT, सिर्फ़ BNB Smart Chain (BEP20):**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

0.01 USDT से ज़्यादा भेजें: इससे छोटी रकम शायद credit न हो।

**USDT, सिर्फ़ Tron (TRC20):**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

0.01 USDT से ज़्यादा भेजें: इससे छोटी रकम शायद credit न हो।

## लाइसेंस

इस काम के लिए MIT। Qwen4 से कॉपी की गई फ़ाइलें (tokenizer, chat template, metadata और मूल weights) अपना Apache-2.0 लाइसेंस बनाए रखती हैं: [NOTICE](../../NOTICE) देखें।

निर्माता: Josué Iñaki Pico (Aero-by-AI)। स्वतंत्र काम, Qwen टीम से कोई संबंध नहीं।
