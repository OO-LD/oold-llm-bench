# CHANGELOG

<!-- version list -->

## v0.10.1 (2026-11-28)

### Bug Fixes

- **corpus**: Digest a module in the same order on every platform
  ([`5ce205b`](https://github.com/OO-LD/oold-llm-bench/commit/5ce205b8850b8e4be474ee84cb8332c981783dd7))

### Continuous Integration

- Fetch the schema.org module before the tests
  ([`96c5251`](https://github.com/OO-LD/oold-llm-bench/commit/96c5251ea1ad82c9f52ef61c171ba9f0f67df1c8))

### Documentation

- Show the playground building a recipe graph in zen mode
  ([`625b593`](https://github.com/OO-LD/oold-llm-bench/commit/625b593a19cf07fdcafd4d918296d7514d52af49))


## v0.10.0 (2026-11-28)

### Bug Fixes

- **corpus**: Make the profile a load-time reading, not a module constant
  ([`9dfc8d1`](https://github.com/OO-LD/oold-llm-bench/commit/9dfc8d160869d442f76009ebd18bc69dedb45a4c))

- **corpus**: Make two supply documents different answers
  ([`71287ba`](https://github.com/OO-LD/oold-llm-bench/commit/71287babeb5da08688085030eba395102f210625))

- **extract**: A nested object naming a class is an entity, not a string
  ([`0a449e5`](https://github.com/OO-LD/oold-llm-bench/commit/0a449e57f65efc1152d4bc60d2e08a9abc856304))

- **playground**: Answer the keyed extract in the shape it asks for
  ([`38cbcbc`](https://github.com/OO-LD/oold-llm-bench/commit/38cbcbc232416bab044ee322ad428ffedb1781fc))

- **playground**: Build a pasted document's shape over its whole catalogue
  ([`b1f97a0`](https://github.com/OO-LD/oold-llm-bench/commit/b1f97a02c980d3a403cba299f8ef6941b0e2ef50))

- **playground**: Give zen mode the defaults a demonstration needs
  ([`b0d3fcc`](https://github.com/OO-LD/oold-llm-bench/commit/b0d3fcc7217e6d6b523d5be8e11810dedb2e836a))

- **playground**: Import Any, which the paste shape annotations use
  ([`d3368c4`](https://github.com/OO-LD/oold-llm-bench/commit/d3368c469fefadf03fb77467e39195e3bd9cf5b3))

- **playground**: Make a pasted document a request a provider will take
  ([`bbd60f4`](https://github.com/OO-LD/oold-llm-bench/commit/bbd60f48e3c1c2253dab004ac6218750902e2433))

- **playground**: Never ask the judge about a thing with no identity
  ([`097b073`](https://github.com/OO-LD/oold-llm-bench/commit/097b073b5f5c30a96936ad757e1b8a472796ee11))

- **playground**: Offer the ask step the relations the graph is made of
  ([`e6626ea`](https://github.com/OO-LD/oold-llm-bench/commit/e6626ea6f78871033ddbf895da78adc805417ddb))

- **steps**: Score the fillable step in the vocabulary it was offered
  ([`d54773b`](https://github.com/OO-LD/oold-llm-bench/commit/d54773b21fbec86929ef4ac4a9d4fd3c32e2c3a3))

### Build System

- Pin oold to the commit the agent features landed in
  ([`bc84002`](https://github.com/OO-LD/oold-llm-bench/commit/bc84002cf04e753e55adeb663c23a134a80b6d8c))

### Documentation

- Add a playground quickstart with the minimal credentials
  ([`0c6a331`](https://github.com/OO-LD/oold-llm-bench/commit/0c6a33138268c9db7907fbfda609585577474395))

- What each provider's grammar compiler accepts, measured
  ([`73521ba`](https://github.com/OO-LD/oold-llm-bench/commit/73521ba63c4240b8516d38d910f0379b3f36fca8))

### Features

- **bench**: Declare the 2026-10 deployments, and what they refuse
  ([`cb01773`](https://github.com/OO-LD/oold-llm-bench/commit/cb01773650a3676d2c7cb15ae4b817fdd40d6fb0))

- **bench**: Declare the property step's answer form and constraint
  ([`c484021`](https://github.com/OO-LD/oold-llm-bench/commit/c484021cf85fa644d5ce722f36d7d150737a6f79))

- **bench**: Declare the supply grid and let a chain draw from one
  ([`27ab2ea`](https://github.com/OO-LD/oold-llm-bench/commit/27ab2eaa86a8cf16cc2c98587b6437051ec970c2))

- **bench**: Register the union constraint as a binding grammar too
  ([`f6c7ef3`](https://github.com/OO-LD/oold-llm-bench/commit/f6c7ef3446caae1c7f302d7398ee58865afdc4dc))

- **corpus**: A measurement's value is a number
  ([`a2b3533`](https://github.com/OO-LD/oold-llm-bench/commit/a2b3533b82f60ed54a3c7af47c380f6ba8b3d0f6))

- **corpus**: An embedded object holds what it inherits
  ([`d3e90ca`](https://github.com/OO-LD/oold-llm-bench/commit/d3e90ca7636e1279032929edb69844894f48255d))

- **corpus**: Apply a graph preference profile as a merge patch
  ([`9cadc81`](https://github.com/OO-LD/oold-llm-bench/commit/9cadc81c3959684af2872a2773a4c4820e244bce))

- **corpus**: Corpus for the reified supply relation
  ([`10e5b05`](https://github.com/OO-LD/oold-llm-bench/commit/10e5b05ede7471fbc05b97357dcbaf4ea6d2dd1d))

- **corpus**: Make an entity what has identity and nest the rest
  ([`5317811`](https://github.com/OO-LD/oold-llm-bench/commit/5317811dd96df45b55b9d4501113fceab3c611c7))

- **corpus**: Nothing written inside another is a thing somebody owns
  ([`5424493`](https://github.com/OO-LD/oold-llm-bench/commit/5424493b3641685ea86640eaeacf8d708b25ffcb))

- **corpus**: Render a nested object from the preference profile
  ([`f91c424`](https://github.com/OO-LD/oold-llm-bench/commit/f91c424267fc56bd6b245e7a03e62995ff553fbc))

- **corpus**: Say which offered properties can reach each class
  ([`c771a5a`](https://github.com/OO-LD/oold-llm-bench/commit/c771a5a330e0072f917aff38f414e3d0270be831))

- **corpus**: State a preference once, and write the profile back out
  ([`4dc87aa`](https://github.com/OO-LD/oold-llm-bench/commit/4dc87aaf0385b16a85234c93a36104cf95b18ffa))

- **corpus**: State an inherited property only where nothing else does
  ([`1a5d676`](https://github.com/OO-LD/oold-llm-bench/commit/1a5d676e51899c5da7bf12c0ac63d1132b02ee35))

- **grading**: Match a written-inside object through its parent
  ([`1544440`](https://github.com/OO-LD/oold-llm-bench/commit/1544440f15fd4e1f95d16a65a03d66b9ec9b41f3))

- **playground**: Ask the graph a question over SPARQL
  ([`cf6a716`](https://github.com/OO-LD/oold-llm-bench/commit/cf6a716a47f40153216975bf9383b9b1be5d2f0d))

- **playground**: Ask the graph in zen, and say it in plain words
  ([`5554562`](https://github.com/OO-LD/oold-llm-bench/commit/5554562260d59e6f593b6bec8caec656dbacfa0b))

- **playground**: Ask with the model that queries, extract with the one that reads
  ([`fa864f8`](https://github.com/OO-LD/oold-llm-bench/commit/fa864f8b287c29fcc9ee6da093c25132c15ea6d9))

- **playground**: Give the ask step the schema as Turtle, not a name list
  ([`9157be1`](https://github.com/OO-LD/oold-llm-bench/commit/9157be1b01835c2e3dcec54d7f478cb9b0df04c5))

- **playground**: Name a node by what it is and an edge as schema.org does
  ([`2f8b1fa`](https://github.com/OO-LD/oold-llm-bench/commit/2f8b1fad0877e3649f5d9f8aa1b6fabd5a33d00f))

- **playground**: Run zen on the arm that can express a relation
  ([`797a82f`](https://github.com/OO-LD/oold-llm-bench/commit/797a82f015a72ae42dec5eae1b3e3c03feeb47a4))

- **playground**: Zen mode, and a status line that names the step
  ([`316141b`](https://github.com/OO-LD/oold-llm-bench/commit/316141bb183d5b626db2a8351c318f975db640f7))


## v0.9.0 (2026-10-12)

### Features

- **corpus**: A reading rule that leaves a property one option
  ([`7742924`](https://github.com/OO-LD/oold-llm-bench/commit/7742924fd53aeec0e1bf489a615b906f49218ed6))


## v0.8.0 (2026-10-12)

### Bug Fixes

- **config**: Silence a model that thinks unless it is told not to
  ([`fd91d22`](https://github.com/OO-LD/oold-llm-bench/commit/fd91d220c20e0e45a70f1fb00d5fffb34d371a58))

- **corpus**: Describe the class the schema offers, not the one it declares
  ([`61f2c81`](https://github.com/OO-LD/oold-llm-bench/commit/61f2c81e436c1d98ee472d05b397f1d406262ba1))

### Features

- **corpus**: Offer a class the relations its parent declares
  ([`8a573b9`](https://github.com/OO-LD/oold-llm-bench/commit/8a573b984c939a05d8d251131d0e3313b681864e))

- **corpus**: Offer every class, and never a slot that says nothing
  ([`78ab6ec`](https://github.com/OO-LD/oold-llm-bench/commit/78ab6ec956bb782eb2797ac54e6a513102b1558a))


## v0.7.0 (2026-10-10)

### Features

- **corpus**: Give an object-valued property its range
  ([`d15ff4c`](https://github.com/OO-LD/oold-llm-bench/commit/d15ff4c71e2050583fb212e26f1f43050b31cfe1))


## v0.6.0 (2026-10-10)

### Features

- **corpus**: A value object is not a class to plan an entity for
  ([`98efba8`](https://github.com/OO-LD/oold-llm-bench/commit/98efba843767d1386c0b63de95f4cb585e2ef66c))

- **playground**: A toggle for the object slots the condition offers
  ([`9004478`](https://github.com/OO-LD/oold-llm-bench/commit/9004478b33f6e892ddc595eb31e94d76bcc81d8b))


## v0.5.0 (2026-10-10)

### Features

- **corpus**: Offer an object-valued property as an object to fill
  ([`a1ff28e`](https://github.com/OO-LD/oold-llm-bench/commit/a1ff28e491af6e49bf24b9f43cac49baf2d2afca))


## v0.4.2 (2026-10-10)

### Bug Fixes

- **playground**: Draw only from classes deep enough for the draw
  ([`c2e6df8`](https://github.com/OO-LD/oold-llm-bench/commit/c2e6df8ff6e5176eb6d4c66cc0191c48d930e722))

### Chores

- Pin the agent to the kept name slot and multi-value prompt
  ([`ac94081`](https://github.com/OO-LD/oold-llm-bench/commit/ac94081fc14b6091431565c6cd65f3251dc5a6bf))


## v0.4.1 (2026-10-10)

### Bug Fixes

- **grading**: A canonical form is not an ungrounded value
  ([`16d7d35`](https://github.com/OO-LD/oold-llm-bench/commit/16d7d35126fa7857a10ef15ce0a49dd69b1e98a4))


## v0.4.0 (2026-10-10)

### Features

- **corpus**: Require the written form of a lexical slot
  ([`d029af7`](https://github.com/OO-LD/oold-llm-bench/commit/d029af7ff3daf004d85e7ab8efd2ab7ec23e4a83))

- **grading**: Report a value named in more words, and compare dates
  ([`6d9b5dd`](https://github.com/OO-LD/oold-llm-bench/commit/6d9b5dd588a82abce24cbd257604e079bf2f842a))


## v0.3.1 (2026-10-10)

### Bug Fixes

- **grading**: Compare a duration as the interval it states
  ([`13f3fe8`](https://github.com/OO-LD/oold-llm-bench/commit/13f3fe81eceb55ce35b5d95db1e601de887aa50b))


## v0.3.0 (2026-10-10)

### Features

- **corpus**: Read an object-valued property as an embedding
  ([`f12fbba`](https://github.com/OO-LD/oold-llm-bench/commit/f12fbbafb1cc7ef0d173f1da184a9a54b0e5d16a))

- **experiments**: Declare a grid over the pages that nest entities
  ([`a14fa16`](https://github.com/OO-LD/oold-llm-bench/commit/a14fa165b627188a4e8dfbae5be0c2e70d7b59c1))

- **graph**: Draw an embedded entity apart from a top-level one
  ([`d004272`](https://github.com/OO-LD/oold-llm-bench/commit/d00427222aa3f20a850c229c318b4d18316c1676))


## v0.2.0 (2026-10-10)

### Bug Fixes

- A property the corpus has never credited is not offered
  ([`3ce0ef2`](https://github.com/OO-LD/oold-llm-bench/commit/3ce0ef27b8a7ec79daff340df3bb94e0118899d4))

### Features

- Every entity records the words it is referred to by
  ([`116c54d`](https://github.com/OO-LD/oold-llm-bench/commit/116c54d18c2f2dceb0af56ff8f061207fd5830b8))

- Name is truth where the document names by title, and steps report both ways of being wrong
  ([`de8e571`](https://github.com/OO-LD/oold-llm-bench/commit/de8e57124da4ba323361404c4c97161d3df3e256))

- Name the training set in every adapter name
  ([`65a948b`](https://github.com/OO-LD/oold-llm-bench/commit/65a948be16fd2081d3144e300da8ee72d3d7003e))

- Offer each slot in the vocabulary the truth came from
  ([`300d0e4`](https://github.com/OO-LD/oold-llm-bench/commit/300d0e4538f76bc49d1dda06bfc969949f9691cd))

- Real text answers what an entity is called, and refuses a lead it did not measure
  ([`1b5e39b`](https://github.com/OO-LD/oold-llm-bench/commit/1b5e39bad6e0c1ab163c9855002b4c4764e36077))

- Reasoning is a run flag, because the providers disagree about it
  ([`49fcde9`](https://github.com/OO-LD/oold-llm-bench/commit/49fcde92c718ca7e1ed16d75aac36bfa1df47211))

- Score one step against the answer the corpus already holds
  ([`0ccb66c`](https://github.com/OO-LD/oold-llm-bench/commit/0ccb66c86edce5165cf214abd416d8479ef52b22))

- The leads load from the Hub, pinned
  ([`e387a30`](https://github.com/OO-LD/oold-llm-bench/commit/e387a3077638449a24880686e2c2d3aa032c236f))

- The property step is shown schema.org's own comments
  ([`d9a88a7`](https://github.com/OO-LD/oold-llm-bench/commit/d9a88a72497c1e48aba7808c4f5c6ff08e5453dd))

- **corpus**: Add sequence, linked-article and Wikidata OO-LD sources
  ([`e054990`](https://github.com/OO-LD/oold-llm-bench/commit/e054990934236ad781f5a281d21ba05a778c6fba))

- **grading**: Read a property against the vocabulary that defines it
  ([`f34856a`](https://github.com/OO-LD/oold-llm-bench/commit/f34856a2345a64348f305e7d7881f26bf8d01f9c))

- **playground**: Carry the plan mention into the graph
  ([`b3a8b51`](https://github.com/OO-LD/oold-llm-bench/commit/b3a8b51e2773631540b7eba5418151aea4056a04))

- **steps**: Declare the step and dedup grids, with their fault buckets
  ([`7fb472f`](https://github.com/OO-LD/oold-llm-bench/commit/7fb472fd6b09b8612b7ccfa133202df87e5dac13))


## v0.1.0 (2026-10-06)

- Initial Release
